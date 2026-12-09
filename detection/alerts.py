"""
Alerts for serious incidents.

Why: logging an incident is passive - someone has to look at the dashboard.
An alert pushes the problem to a person immediately:
  * sound  - a beep on the monitoring computer (no setup needed)
  * telegram - a message with the incident photo to a phone (optional)

Telegram credentials are NEVER stored in config.yaml (which goes to GitHub).
They are read from environment variables or from detection/alerts_secrets.yaml,
which is listed in .gitignore:

    telegram_bot_token: "123456:ABC..."
    telegram_chat_id: "123456789"

Messages are sent in a background thread so the video never freezes.
"""

import os
import sys
import threading
import time
from pathlib import Path

import yaml

from config_loader import project_path

SECRETS_PATH = Path(__file__).resolve().parent / "alerts_secrets.yaml"
LEVEL_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def load_secrets(path=SECRETS_PATH):
    secrets = {}
    if Path(path).exists():
        with open(path, "r", encoding="utf-8") as handle:
            secrets = yaml.safe_load(handle) or {}
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or secrets.get("telegram_bot_token")
    chat = os.environ.get("TELEGRAM_CHAT_ID") or secrets.get("telegram_chat_id")
    return (str(token).strip() if token else None, str(chat).strip() if chat else None)


def beep():
    if sys.platform.startswith("win"):
        import winsound
        winsound.Beep(1200, 250)
        winsound.Beep(1200, 250)
    else:
        print("\a", end="", flush=True)


class AlertManager:
    def __init__(self, config, secrets_path=SECRETS_PATH, sender=None):
        alerts = config.get("alerts", {}) or {}
        self.min_level = str(alerts.get("min_level", "HIGH")).upper()
        self.sound = bool(alerts.get("sound", True))
        self.telegram = bool(alerts.get("telegram", False))
        self.min_gap = float(alerts.get("min_seconds_between", 30))
        self._last_sent = -1e9
        self.token, self.chat_id = load_secrets(secrets_path)
        self._sender = sender or self._send_telegram
        if self.telegram and not (self.token and self.chat_id):
            print("Telegram alerts are on but no bot token / chat id was found - "
                  "see detection/alerts.py. Continuing without Telegram.")
            self.telegram = False

    def should_alert(self, level):
        return LEVEL_RANK.get(level, 0) >= LEVEL_RANK.get(self.min_level, 2)

    def __call__(self, incident):
        """Called by SafetyMonitor after an incident is saved."""
        if not self.should_alert(incident.get("risk_level", "LOW")):
            return False
        now = time.monotonic()
        if now - self._last_sent < self.min_gap:
            return False
        self._last_sent = now

        if self.sound:
            threading.Thread(target=beep, daemon=True).start()
        if self.telegram:
            threading.Thread(target=self._sender, args=(incident,), daemon=True).start()
        return True

    def _send_telegram(self, incident):
        import requests

        caption = (
            f"SAFETY ALERT #{incident.get('id')}\n"
            f"{incident.get('risk_level')} risk ({incident.get('risk_score')}/100)\n"
            f"{incident.get('description')}\n"
            f"Source: {incident.get('source')}"
        )
        if incident.get("ai_note") and incident.get("ai_verdict") not in (None, "skipped"):
            caption += f"\nAI check ({incident['ai_verdict']}): {incident['ai_note']}"
        caption = caption[:1000]   # Telegram photo captions are limited to 1024 characters
        base = f"https://api.telegram.org/bot{self.token}"
        try:
            snapshot = incident.get("snapshot_path")
            path = project_path(snapshot) if snapshot else None
            if path and path.exists():
                with open(path, "rb") as photo:
                    response = requests.post(
                        f"{base}/sendPhoto",
                        data={"chat_id": self.chat_id, "caption": caption},
                        files={"photo": photo}, timeout=15,
                    )
            else:
                response = requests.post(
                    f"{base}/sendMessage",
                    data={"chat_id": self.chat_id, "text": caption}, timeout=15,
                )
            if not response.ok:
                print("Telegram alert failed:", response.status_code, response.text[:200])
        except Exception as error:
            print("Telegram alert failed:", error)
