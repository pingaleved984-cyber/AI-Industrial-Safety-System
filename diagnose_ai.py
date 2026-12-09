"""
Find out why the Gemini check is slow or failing.

    python diagnose_ai.py

Uses the key saved by setup_ai.py. Runs a few small requests, from the
simplest (a text question) to the real check (image + JSON answer). It
prints how long each one takes and Google's exact error message, so the
failing step can be identified. Your key is never printed.
"""

import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "detection"))

from ai_verifier import API_ROOT, RESPONSE_SCHEMA, load_api_key  # noqa: E402

TIMEOUT = 90


def call(key, model, body):
    request = urllib.request.Request(
        f"{API_ROOT}/models/{model}:generateContent", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key}, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            data = json.loads(response.read().decode())
        took = time.perf_counter() - start
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        return f"OK in {took:.1f} s -> {text[:90]!r}"
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except Exception:
            pass
        return f"HTTP {error.code} after {time.perf_counter() - start:.1f} s: {detail[:200]}"
    except Exception as error:
        return f"{type(error).__name__} after {time.perf_counter() - start:.1f} s: {error}"


def main():
    key = load_api_key()
    if not key:
        print("No saved key - run  python setup_ai.py  first.")
        return 1

    request = urllib.request.Request(f"{API_ROOT}/models?pageSize=200", headers={"x-goog-api-key": key})
    with urllib.request.urlopen(request, timeout=30) as response:
        models = [m["name"].split("/", 1)[1] for m in json.loads(response.read())["models"]
                  if "generateContent" in m.get("supportedGenerationMethods", [])]
    print("Models for generateContent:", ", ".join(models), "\n")

    flash = [m for m in models if "flash" in m and not any(
        b in m for b in ("image", "tts", "audio", "live", "embedding"))]
    lite = [m for m in flash if "lite" in m]
    to_test = []
    for m in flash[:2] + lite[:2] + [m for m in models if m.endswith("-latest")][:2]:
        if m not in to_test:
            to_test.append(m)

    image = np.full((240, 160, 3), 200, np.uint8)
    cv2.rectangle(image, (40, 40), (120, 220), (255, 128, 0), 3)
    jpeg = base64.b64encode(cv2.imencode(".jpg", image)[1].tobytes()).decode()
    tests = {
        "A text only": {"contents": [{"parts": [{"text": "Reply with the single word OK."}]}]},
        "B text, low thinking": {"contents": [{"parts": [{"text": "Reply with the single word OK."}]}],
                                 "generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}}},
        "C image": {"contents": [{"parts": [{"text": "Describe this image in five words."},
                                            {"inline_data": {"mime_type": "image/jpeg", "data": jpeg}}]}]},
        "D image + JSON": {"contents": [{"parts": [
            {"text": "Is there a person inside the blue rectangle? Answer the fields."},
            {"inline_data": {"mime_type": "image/jpeg", "data": jpeg}}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                 "responseSchema": RESPONSE_SCHEMA}},
    }
    for model in to_test:
        print(model)
        for name, body in tests.items():
            result = call(key, model, body)
            print(f"   {name:<22} {result}")
            if name == "A text only" and not result.startswith("OK"):
                print("   (skipping the other tests for this model)")
                break
        print()
    print("Copy everything above and send it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
