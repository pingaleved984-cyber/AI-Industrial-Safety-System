"""
One-time setup of the AI (Gemini) incident verification.

Run from the project folder:
    python setup_ai.py

It will:
  1. ask for your Gemini API key (from https://aistudio.google.com),
  2. check the key and pick a Gemini "flash" model it can use,
  3. save the key to detection/alerts_secrets.yaml (git-ignored, never uploaded),
     keeping your Telegram settings in that file,
  4. switch the  ai:  section on in config.yaml,
  5. run one test check on a test image and print what the AI saw.
"""

import os
import re
import sys
import urllib.error
from getpass import getpass
from pathlib import Path

import cv2
import yaml

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "detection"))

from ai_verifier import SECRETS_PATH, AIVerifier, crop_worker, list_flash_models, load_api_key  # noqa: E402

CONFIG = PROJECT / "config.yaml"

AI_BLOCK = """
# AI verification (stage 2): a vision-language model double-checks each
# incident and explains it. Set up with:  python setup_ai.py
ai:
  enabled: true
  model: {model}
  verify_min_level: LOW          # check every incident (LOW, MEDIUM, HIGH)
  block_alerts_on_reject: true   # no phone alert when the AI says "false alarm"
  max_requests_per_minute: 10    # stay inside the free quota
"""


def save_key(key, path=SECRETS_PATH):
    secrets = {}
    if path.exists():
        secrets = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    secrets["gemini_api_key"] = key
    path.write_text(yaml.safe_dump(secrets), encoding="utf-8")


def enable_in_config(model, path=None):
    """Turn the ai: section on (or add it), keeping every other line as it is."""
    path = path or CONFIG
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not re.search(r"(?m)^ai:\s*$", text):
        path.write_text(text.rstrip("\n") + "\n" + AI_BLOCK.format(model=model), encoding="utf-8")
        return
    lines, inside = text.splitlines(), False
    for i, line in enumerate(lines):
        if line and not line[0].isspace():
            inside = line.startswith("ai:")
            continue
        if inside and line.strip().startswith("enabled:"):
            lines[i] = re.sub(r"enabled:\s*\w+", "enabled: true", line)
        elif inside and line.strip().startswith("model:"):
            lines[i] = re.sub(r"model:\s*\S+", f"model: {model}", line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


PERSON_CLASS = 8   # "Person" in datasets/data.yaml


def test_worker():
    """A test image and the box of its largest labelled person (or None)."""
    folder = PROJECT / "datasets" / "test"
    for image_path in sorted((folder / "images").glob("*.jpg")) if folder.exists() else []:
        label = folder / "labels" / (image_path.stem + ".txt")
        image = cv2.imread(str(image_path))
        if image is None or not label.exists():
            continue
        h, w = image.shape[:2]
        boxes = []
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and int(parts[0]) == PERSON_CLASS:
                cx, cy, bw, bh = map(float, parts[1:])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        if boxes:
            box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            if box[3] - box[1] > 0.3 * h:
                return image_path, image, box
    return None


def clean(text):
    return text.strip().strip('"').strip("'").replace("\x16", "").strip()


def read_key():
    """Ask for the key; fall back to visible input when hidden pasting fails."""
    key = clean(getpass("Paste your Gemini API key (hidden as you type), then press Enter: "))
    if not key:
        print("Nothing was received - in some terminals pasting into a hidden prompt does not work.")
    elif len(key) < 20 or " " in key:
        print(f"Received {len(key)} characters starting with '{key[:2]}', which does not look like a key.")
    else:
        return key
    print("\nTry again with VISIBLE input (the key will show on screen - "
          "do not take a screenshot of it, and clear the screen afterwards with  cls ).")
    key = clean(input("Paste the key here (right-click or Ctrl+V), then press Enter: "))
    if len(key) < 20 or " " in key:
        print(f"Received {len(key)} characters - that is not a key. Nothing was saved.\n"
              "Copy the key again from aistudio.google.com/apikey (use its Copy button).")
        return None
    os.system("cls" if os.name == "nt" else "clear")   # do not leave the key on screen
    return key


def setup():
    print("AI verification setup (Google Gemini)\n")
    key = read_key()
    if key is None:
        return 1

    try:
        models = list_flash_models(key)
    except urllib.error.HTTPError as error:
        print(f"Google rejected the key (HTTP {error.code}). Check that you copied all of it.")
        return 1
    except Exception as error:
        print("Could not reach the Gemini API:", error)
        return 1
    if not models:
        print("The key works, but no Gemini 'flash' model is available to it.")
        return 1
    print("Key OK.")
    save_key(key)
    print(f"Saved the key to {SECRETS_PATH.relative_to(PROJECT)} (this file is git-ignored)")
    return test_models(key, models)


def test_models(key, models):
    """Try the models one by one on a test worker and keep the first that answers."""
    sample = test_worker()
    candidates = models[:5]
    if sample is None:
        enable_in_config(candidates[0])
        print(f"No test image found - using model {candidates[0]} without a test.")
        return 0
    image_path, image, box = sample
    crop = crop_worker(image, box)
    print(f"\nTesting on a worker in {image_path.name} (each try can take up to a minute) ...")
    for model in candidates:
        verifier = AIVerifier({"ai": {"model": model, "timeout_seconds": 60}}, api_key=key)
        print(f"  {model}: ", end="", flush=True)
        result = verifier.verify(crop, "PPE_VIOLATION", ["hardhat"])
        if result["verdict"] == "error":
            print(f"failed after {result['seconds']} s - {result['note']}")
            continue
        print(f"OK in {result['seconds']} s")
        print(f"     verdict: {result['verdict']}")
        print(f"     note   : {result['note']}")
        enable_in_config(model)
        print(f"\nTurned on the  ai:  section in config.yaml with model {model}.")
        print("Done. Every incident will now be checked by the AI (max 10 per minute).")
        print("Run the monitor as usual; use  --no-ai  to switch the check off for one run.")
        return 0
    print("\nNo model answered. Check your internet connection and run  python setup_ai.py --test")
    return 1


def main():
    if "--test" in sys.argv:          # re-test with the key that is already saved
        key = load_api_key()
        if not key:
            print("No saved key - run  python setup_ai.py  first.")
            return 1
        print("AI verification test (using the saved key)\n")
        try:
            return test_models(key, list_flash_models(key))
        except Exception as error:
            print("Could not reach the Gemini API:", error)
            return 1
    return setup()


if __name__ == "__main__":
    sys.exit(main())
