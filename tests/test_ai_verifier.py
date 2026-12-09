"""Tests for the AI verification stage - no network: the HTTP call is faked."""

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import ai_verifier
import database
from ai_verifier import AIVerifier, VerificationQueue, crop_worker, decide, describe_claim
from config_loader import load_config
from ppe_detector import Detection, assign_ppe_to_workers
from safety_monitor import SafetyMonitor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup_ai  # noqa: E402


def fake_post(answer):
    calls = []

    def post(url, payload, headers, timeout):
        calls.append((url, payload, headers))
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}}]}
    post.calls = calls
    return post


def answer(person=True, hardhat="not_visible", vest="not_visible", mask="not_visible"):
    return dict(is_real_person=person, hardhat=hardhat, vest=vest, mask=mask,
                description="A worker standing near scaffolding.")


# ------------------------------------------------------------------ decisions
@pytest.mark.parametrize("ans, claimed, expected", [
    (answer(person=False), ["hardhat"], "rejected"),
    (answer(hardhat="missing"), ["hardhat"], "confirmed"),
    (answer(hardhat="worn"), ["hardhat"], "rejected"),
    (answer(hardhat="worn", vest="missing"), ["hardhat", "vest"], "confirmed"),
    (answer(hardhat="worn", vest="worn"), ["hardhat", "vest"], "rejected"),
    (answer(hardhat="not_visible"), ["hardhat"], "uncertain"),
    (answer(), [], "confirmed"),                       # zone incident, real person
])
def test_decide(ans, claimed, expected):
    assert decide(ans, claimed)[0] == expected


def test_claim_text():
    assert "safety helmet" in describe_claim("PPE_VIOLATION", ["hardhat"])
    assert "restricted area" in describe_claim("RESTRICTED_ZONE", [])
    assert "machinery" in describe_claim("MACHINERY_PROXIMITY", [])


def test_crop_marks_worker_and_limits_size():
    frame = np.zeros((2000, 3000, 3), dtype=np.uint8)
    crop = crop_worker(frame, (1000, 500, 1400, 1500))
    assert max(crop.shape[:2]) <= 768
    assert crop[..., 0].max() == 255                    # blue outline drawn


# ------------------------------------------------------------------ API call
def test_request_contains_image_and_key_and_is_parsed():
    post = fake_post(answer(hardhat="missing"))
    verifier = AIVerifier({"ai": {"model": "gemini-test"}}, api_key="k" * 39, post=post)
    result = verifier.verify(np.zeros((300, 200, 3), np.uint8), "PPE_VIOLATION", ["hardhat"])
    assert result["verdict"] == "confirmed"
    url, payload, headers = post.calls[0]
    assert url.endswith("/models/gemini-test:generateContent")
    assert headers["x-goog-api-key"] == "k" * 39
    image = payload["contents"][0]["parts"][1]["inline_data"]
    assert base64.b64decode(image["data"])[:2] == b"\xff\xd8"           # a JPEG
    assert payload["generationConfig"]["responseMimeType"] == "application/json"


def test_network_failure_gives_error_not_exception():
    def broken(*_):
        raise TimeoutError("no internet")
    verifier = AIVerifier({}, api_key="x" * 39, post=broken)
    result = verifier.verify(np.zeros((50, 50, 3), np.uint8), "PPE_VIOLATION", ["vest"])
    assert result["verdict"] == "error" and "no internet" in result["note"]


def test_key_from_secrets_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    secrets = tmp_path / "s.yaml"
    secrets.write_text("telegram_chat_id: '1'\ngemini_api_key: abc\n")
    assert ai_verifier.load_api_key(secrets) == "abc"
    monkeypatch.setenv("GEMINI_API_KEY", "fromenv")
    assert ai_verifier.load_api_key(secrets) == "fromenv"


# ------------------------------------------------------------------ queue + alerts
class FixedVerifier:
    def __init__(self, verdict):
        self.verdict = verdict

    def verify(self, crop, incident_type, missing):
        return dict(verdict=self.verdict, note=f"AI {self.verdict}", answer={})


def run_queue(verdict, level="HIGH", box=(10, 10, 60, 120)):
    stored, alerts = [], []
    q = VerificationQueue({"ai": {"verify_min_level": "MEDIUM"}}, verifier=FixedVerifier(verdict),
                          store=lambda *a: stored.append(a), alert=alerts.append)
    q.submit(np.zeros((200, 200, 3), np.uint8), box,
             dict(id=7, incident_type="PPE_VIOLATION", risk_level=level, missing=["hardhat"]))
    q.close(wait_seconds=5)
    return stored, alerts


def test_false_alarm_is_stored_and_alert_blocked():
    stored, alerts = run_queue("rejected")
    assert stored == [(7, "rejected", "AI rejected")]
    assert alerts == []


def test_confirmed_incident_alerts_with_ai_note():
    stored, alerts = run_queue("confirmed")
    assert stored[0][1] == "confirmed"
    assert alerts[0]["ai_verdict"] == "confirmed" and alerts[0]["ai_note"] == "AI confirmed"


def test_ai_failure_still_alerts():
    stored, alerts = run_queue("error")
    assert stored[0][1] == "error" and len(alerts) == 1


def test_low_risk_or_no_box_skips_ai_but_keeps_alert_path():
    for kwargs in (dict(level="LOW"), dict(box=None)):
        stored, alerts = run_queue("rejected", **kwargs)
        assert stored == [] and len(alerts) == 1


def test_rate_limit():
    q = VerificationQueue({"ai": {"max_requests_per_minute": 2}}, verifier=FixedVerifier("confirmed"),
                          start=False)
    assert [q._rate_ok() for _ in range(3)] == [True, True, False]


# ------------------------------------------------------------------ monitor integration
class OneSceneDetector:
    def detect(self, frame):
        persons = [Detection("Person", 0.9, (20, 100, 120, 400))]
        ppe = [Detection("NO-Hardhat", 0.8, (50, 100, 90, 140))]
        workers, unassigned = assign_ppe_to_workers(persons, ppe)
        return workers, unassigned, persons + ppe


class RecordingQueue:
    def __init__(self):
        self.jobs = []

    def submit(self, frame, box, incident):
        self.jobs.append((box, incident))


def test_monitor_sends_incident_with_worker_box_to_ai():
    config = load_config()
    config["incidents"].update(confirm_frames=1, cooldown_seconds=10, save_snapshots=False)
    queue, alerts = RecordingQueue(), []
    monitor = SafetyMonitor(config, OneSceneDetector(), save_incident=lambda **kw: 1,
                            alert=alerts.append, verifier=queue)
    monitor.process(np.zeros((480, 640, 3), np.uint8), "camera:0")
    assert len(queue.jobs) == 1 and alerts == []          # the alert now goes via the AI queue
    box, incident = queue.jobs[0]
    assert tuple(box) == (20, 100, 120, 400)
    assert incident["id"] == 1 and "box" not in incident


# ------------------------------------------------------------------ storage + setup
def test_ai_result_saved_in_database(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "t.db")
    database.initialize_database()
    incident_id = database.save_incident("PPE_VIOLATION", 45, "MEDIUM", "test")
    database.update_ai_result(incident_id, "rejected", "AI sees PPE worn")
    row = database.get_all_incidents()[0]
    assert row["ai_verdict"] == "rejected" and row["ai_note"] == "AI sees PPE worn"


def test_setup_keeps_telegram_secrets_and_config_comments(tmp_path):
    secrets = tmp_path / "secrets.yaml"
    secrets.write_text("telegram_bot_token: abc\ntelegram_chat_id: '5'\n")
    setup_ai.save_key("NEWKEY", secrets)
    text = secrets.read_text()
    assert "telegram_bot_token: abc" in text and "gemini_api_key: NEWKEY" in text

    config = tmp_path / "config.yaml"
    config.write_text("# my comment\nalerts:\n  telegram: true\n")
    setup_ai.enable_in_config("gemini-x-flash", config)
    setup_ai.enable_in_config("gemini-y-flash", config)       # second run updates, no duplicate
    text = config.read_text()
    assert "# my comment" in text and "telegram: true" in text
    assert text.count("\nai:") == 1 and "model: gemini-y-flash" in text and "enabled: true" in text


def test_thinking_kept_low_and_dropped_if_model_refuses():
    import urllib.error
    assert ai_verifier.thinking_config("gemini-2.5-flash") == {"thinkingBudget": 0}
    assert ai_verifier.thinking_config("gemini-3.8-flash") == {"thinkingLevel": "low"}
    assert ai_verifier.thinking_config("gemini-flash-latest") is None

    sent = []

    def post(url, payload, headers, timeout):
        sent.append(json.loads(json.dumps(payload["generationConfig"])))
        if "thinkingConfig" in payload["generationConfig"]:
            raise urllib.error.HTTPError(url, 400, "Bad Request", {}, None)
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(answer(hardhat="missing"))}]}}]}
    verifier = AIVerifier({"ai": {"model": "gemini-3.8-flash"}}, api_key="k" * 39, post=post)
    assert verifier.verify(np.zeros((80, 80, 3), np.uint8), "PPE_VIOLATION", ["hardhat"])["verdict"] == "confirmed"
    assert "thinkingConfig" in sent[0] and "thinkingConfig" not in sent[1]
    verifier.verify(np.zeros((80, 80, 3), np.uint8), "PPE_VIOLATION", ["hardhat"])
    assert "thinkingConfig" not in sent[2]          # remembered for later calls
