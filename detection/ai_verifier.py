"""
AI verification of incidents with a vision-language model (Google Gemini).

Why: YOLO is fast but makes mistakes - a poster can look like a person, a
helmet in shadow can look like a bare head. A large vision-language model
is far too slow to run on every frame, but it is accurate and can explain
what it sees. So the system works in two stages, like a junior and a
senior safety officer:

    stage 1  YOLO11 (every frame, ~40 ms)  -> "possible violation"
    stage 2  Gemini (only for incidents)   -> "confirmed / false alarm"
                                              + one-sentence explanation

The check runs in a background thread, so the video never waits for it.
Its verdict is written to the incident in the database and shown on the
dashboard. When the AI calls an incident a false alarm, the phone alert is
not sent. If the AI cannot be reached, the system "fails open": the alert
is sent anyway, because a missed warning is worse than an extra one.

Setup (once):  python setup_ai.py
The API key is never stored in config.yaml (which goes to GitHub). It is
read from the GEMINI_API_KEY environment variable or from
detection/alerts_secrets.yaml, which is git-ignored.
"""

import base64
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import yaml

SECRETS_PATH = Path(__file__).resolve().parent / "alerts_secrets.yaml"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
LEVEL_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
ITEMS = ("hardhat", "vest", "mask")
ITEM_WORDS = {"hardhat": "safety helmet (hard hat)", "vest": "high-visibility safety vest",
              "mask": "face mask"}
VERDICTS = ("confirmed", "rejected", "uncertain", "error", "skipped")

PROMPT = """You are an industrial safety inspector reviewing a CCTV image.
Look ONLY at the person inside the bright blue rectangle.

An automatic detector flagged this person: {claim}

Answer about the person in the blue rectangle:
- is_real_person: true if it is a real human being (not a poster, statue,
  mannequin, reflection, machine part or empty background).
- hardhat / vest / mask: "worn" if you can clearly see it worn correctly,
  "missing" if you can clearly see the head / torso / face without it,
  "not_visible" if that body part is hidden, cut off or too small to judge.
  A helmet held in the hand or hanging on a belt is "missing".
- description: one short, factual sentence for a safety supervisor
  (max 25 words). No speculation about identity.
Be strict: only say "missing" when you are sure."""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "is_real_person": {"type": "BOOLEAN"},
        "hardhat": {"type": "STRING", "enum": ["worn", "missing", "not_visible"]},
        "vest": {"type": "STRING", "enum": ["worn", "missing", "not_visible"]},
        "mask": {"type": "STRING", "enum": ["worn", "missing", "not_visible"]},
        "description": {"type": "STRING"},
    },
    "required": ["is_real_person", "hardhat", "vest", "mask", "description"],
}


# ---------------------------------------------------------------------- #
def load_api_key(path=SECRETS_PATH):
    key = os.environ.get("GEMINI_API_KEY")
    if not key and Path(path).exists():
        with open(path, "r", encoding="utf-8") as handle:
            key = (yaml.safe_load(handle) or {}).get("gemini_api_key")
    return str(key).strip() if key else None


def describe_claim(incident_type, missing):
    parts = []
    if missing:
        parts.append("not wearing " + " and ".join(ITEM_WORDS.get(m, m) for m in missing))
    if incident_type in ("RESTRICTED_ZONE", "ZONE_AND_PPE"):
        parts.append("standing in a restricted area")
    if incident_type == "MACHINERY_PROXIMITY":
        parts.append("standing too close to heavy machinery")
    return "; ".join(parts) or "possible safety violation"


def crop_worker(frame, box, margin=0.35, max_side=768):
    """
    Cut the worker out with some context around them and outline the
    worker in blue, so the AI knows which person is meant in a crowd.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = int(max(0, x1 - margin * bw)), int(max(0, y1 - 0.2 * bh))
    cx2, cy2 = int(min(w, x2 + margin * bw)), int(min(h, y2 + 0.2 * bh))
    crop = frame[cy1:cy2, cx1:cx2].copy()
    thickness = max(2, round(max(crop.shape[:2]) / 250))
    cv2.rectangle(crop, (int(x1) - cx1, int(y1) - cy1), (int(x2) - cx1, int(y2) - cy1),
                  (255, 128, 0), thickness)           # BGR bright blue
    scale = max_side / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    elif max(crop.shape[:2]) < 256:                    # tiny far-away workers: enlarge a little
        crop = cv2.resize(crop, None, fx=256 / max(crop.shape[:2]), fy=256 / max(crop.shape[:2]),
                          interpolation=cv2.INTER_CUBIC)
    return crop


def decide(answer, claimed_missing):
    """
    Turn the AI's observations into a verdict about the incident.
    confirmed - the AI agrees a claimed item is missing (or, for zone /
                machinery incidents, that it is a real person)
    rejected  - not a real person, or every claimed item is clearly worn
    uncertain - the AI cannot see the relevant body part
    """
    if not answer.get("is_real_person", True):
        return "rejected", "AI: not a real person"
    if not claimed_missing:
        return "confirmed", "AI: real person confirmed"
    seen = {item: answer.get(item, "not_visible") for item in claimed_missing}
    agreed = [i for i, s in seen.items() if s == "missing"]
    if agreed:
        return "confirmed", "AI agrees missing: " + ", ".join(agreed)
    if all(s == "worn" for s in seen.values()):
        return "rejected", "AI sees PPE worn: " + ", ".join(seen)
    return "uncertain", "AI cannot see: " + ", ".join(i for i, s in seen.items() if s == "not_visible")


def thinking_config(model):
    """
    Newer Gemini models "think" before answering, which can take tens of
    seconds. A yes/no visual check needs little thinking, so keep it low.
    """
    name = model.lower()
    if "gemini-2.5" in name:
        return {"thinkingBudget": 0}
    if name.startswith("gemini-") and name[7:8].isdigit() and int(name[7]) >= 3:
        return {"thinkingLevel": "low"}
    return None


def _http_post(url, payload, headers, timeout):
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _http_get(url, headers, timeout):
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def list_flash_models(api_key, timeout=15):
    """Names of Gemini 'flash' models this key can use, best guess first."""
    data = _http_get(f"{API_ROOT}/models?pageSize=200", {"x-goog-api-key": api_key}, timeout)
    names = [m["name"].split("/", 1)[-1] for m in data.get("models", [])
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    flash = [n for n in names if "flash" in n and not any(
        bad in n for bad in ("image", "tts", "audio", "live", "thinking", "exp", "embedding"))]

    def rank(name):
        # "flash-lite" models answer a visual yes/no check in ~1 s; the full
        # "flash" models think for up to a minute first (measured with
        # diagnose_ai.py), which is too slow for live alerts. So: lite first,
        # the stable "-latest" alias before numbered versions, no previews.
        digits = "".join(c if (c.isdigit() or c == ".") else " " for c in name).split()
        version = float(digits[0]) if digits and digits[0].count(".") <= 1 else 0.0
        return ("lite" not in name, not name.endswith("-latest"), "preview" in name, -version, len(name))
    return sorted(flash, key=rank)


# ---------------------------------------------------------------------- #
class AIVerifier:
    """Calls Gemini for one worker crop. Usable on its own (evaluation script)."""

    def __init__(self, config, api_key=None, post=None):
        ai = config.get("ai", {}) or {}
        self.model = str(ai.get("model") or "gemini-flash-lite-latest")
        self.timeout = float(ai.get("timeout_seconds", 45))
        self.api_key = api_key or load_api_key()
        self._post = post or _http_post
        self._thinking = True     # ask "thinking" models to think little (much faster)

    @property
    def ready(self):
        return bool(self.api_key)

    def ask(self, image_bgr, claim):
        ok, jpeg = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("could not encode image")
        payload = {
            "contents": [{"parts": [
                {"text": PROMPT.format(claim=claim)},
                {"inline_data": {"mime_type": "image/jpeg",
                                 "data": base64.b64encode(jpeg.tobytes()).decode("ascii")}},
            ]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                 "responseSchema": RESPONSE_SCHEMA},
        }
        thinking = thinking_config(self.model) if self._thinking else None
        if thinking:
            payload["generationConfig"]["thinkingConfig"] = thinking
        url = f"{API_ROOT}/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        try:
            data = self._post(url, payload, headers, self.timeout)
        except urllib.error.HTTPError as error:
            if error.code != 400 or not thinking:
                raise
            # this model does not accept the thinking setting - ask without it
            self._thinking = False
            payload["generationConfig"].pop("thinkingConfig")
            data = self._post(url, payload, headers, self.timeout)
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        text = text.strip().removeprefix("```json").removesuffix("```").strip()
        return json.loads(text)

    def verify(self, crop_bgr, incident_type, missing):
        """Return a result dict; never raises."""
        start = time.perf_counter()
        try:
            answer = self.ask(crop_bgr, describe_claim(incident_type, missing))
            verdict, reason = decide(answer, list(missing or []))
            note = f"{reason}. {answer.get('description', '').strip()}".strip()
        except urllib.error.HTTPError as error:
            answer, verdict = {}, "error"
            try:
                detail = json.loads(error.read().decode())["error"]["message"]
            except Exception:
                detail = error.reason
            note = f"AI check failed: HTTP {error.code} {detail}"
        except Exception as error:   # network down, quota, bad JSON ...
            answer, verdict = {}, "error"
            note = f"AI check failed: {type(error).__name__}: {str(error)[:120]}"
        return dict(answer=answer, verdict=verdict, note=note[:400],
                    seconds=round(time.perf_counter() - start, 2))


class VerificationQueue:
    """
    Background worker used by the live monitor. For every incident it
    receives a crop, asks the AI, stores the verdict, then decides whether
    the alert should go out.
    """

    def __init__(self, config, verifier=None, store=None, alert=None, start=True):
        ai = config.get("ai", {}) or {}
        self.min_level = str(ai.get("verify_min_level", "LOW")).upper()
        self.block_rejected = bool(ai.get("block_alerts_on_reject", True))
        self.max_per_minute = int(ai.get("max_requests_per_minute", 10))
        self.verifier = verifier or AIVerifier(config)
        self.store = store            # store(incident_id, verdict, note)
        self.alert = alert            # alert(incident_dict)
        self._jobs = queue.Queue(maxsize=int(ai.get("queue_size", 20)))
        self._recent = deque()
        self.results = []             # (incident_id, result) - for tests / summary
        self._thread = threading.Thread(target=self._run, daemon=True)
        if start:
            self._thread.start()

    def wants(self, level):
        return LEVEL_RANK.get(level, 0) >= LEVEL_RANK.get(self.min_level, 0)

    def _rate_ok(self):
        now = time.monotonic()
        while self._recent and now - self._recent[0] > 60:
            self._recent.popleft()
        if len(self._recent) >= self.max_per_minute:
            return False
        self._recent.append(now)
        return True

    def submit(self, frame, box, incident):
        """Called from the video loop; returns at once."""
        if box is None or not self.wants(incident.get("risk_level", "LOW")) or not self._rate_ok():
            self._finish(incident, dict(verdict="skipped", note="", answer={}))
            return False
        try:
            self._jobs.put_nowait((crop_worker(frame, box), incident))
            return True
        except queue.Full:
            self._finish(incident, dict(verdict="skipped", note="AI queue full", answer={}))
            return False

    def _run(self):
        while True:
            job = self._jobs.get()
            if job is None:
                break
            crop, incident = job
            result = self.verifier.verify(crop, incident.get("incident_type"),
                                          incident.get("missing") or [])
            self._finish(incident, result)
            self._jobs.task_done()

    def _finish(self, incident, result):
        incident_id = incident.get("id")
        self.results.append((incident_id, result))
        if result["verdict"] != "skipped" and self.store is not None and incident_id is not None:
            try:
                self.store(incident_id, result["verdict"], result["note"])
            except Exception as error:
                print("Could not store AI verdict:", error)
        if result["verdict"] not in ("skipped",):
            print(f"AI check incident #{incident_id}: {result['verdict'].upper()} - {result['note']}")
        if self.alert is None:
            return
        if result["verdict"] == "rejected" and self.block_rejected:
            print(f"Alert for incident #{incident_id} suppressed - AI judged it a false alarm.")
            return
        try:
            self.alert(dict(incident, ai_verdict=result["verdict"], ai_note=result.get("note")))
        except Exception as error:
            print("Alert failed:", error)

    def close(self, wait_seconds=30):
        """Let queued checks finish (so their verdicts reach the database)."""
        if not self._thread.is_alive():
            return
        deadline = time.monotonic() + wait_seconds
        pending = self._jobs.qsize()
        if pending:
            print(f"Waiting for {pending} AI check(s) to finish ...")
        while self._jobs.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.1)
        try:
            self._jobs.put_nowait(None)
        except queue.Full:
            pass

    def summary(self):
        counts = {v: 0 for v in VERDICTS}
        for _, result in self.results:
            counts[result["verdict"]] = counts.get(result["verdict"], 0) + 1
        return counts
