"""
One-time Telegram alert setup.

Run from the project folder:
    python setup_telegram.py

It will:
  1. ask for your bot token (from @BotFather),
  2. find your chat ID (after you send your bot any message),
  3. save both to detection/alerts_secrets.yaml (git-ignored, never uploaded),
  4. switch `telegram: true` on in config.yaml,
  5. send a test message to your phone.
"""

import re
import sys
from getpass import getpass
from pathlib import Path

import requests
import yaml

PROJECT = Path(__file__).resolve().parent
SECRETS = PROJECT / "detection" / "alerts_secrets.yaml"
CONFIG = PROJECT / "config.yaml"
TOKEN_PATTERN = re.compile(r"^\d{6,12}:[A-Za-z0-9_-]{30,}$")


def api(token, method, **params):
    response = requests.get(f"https://api.telegram.org/bot{token}/{method}", params=params, timeout=15)
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("description", "Telegram API error"))
    return data["result"]


def find_chat_id(token):
    updates = api(token, "getUpdates")
    chats = [u["message"]["chat"] for u in updates if "message" in u]
    return chats[-1]["id"] if chats else None


def enable_in_config(path=None):
    path = path or CONFIG
    text = path.read_text(encoding="utf-8")
    new_text, count = re.subn(r"(?m)^(\s*telegram:\s*)false", r"\1true", text, count=1)
    if count:
        path.write_text(new_text, encoding="utf-8")
    return count == 1


def main():
    print("Telegram alert setup\n")
    token = getpass("Paste your bot token from @BotFather (hidden as you type), then press Enter: ").strip()
    if not TOKEN_PATTERN.match(token):
        print("That does not look like a bot token (format 123456789:ABC...). Nothing was saved.")
        return 1

    try:
        bot = api(token, "getMe")
    except Exception as error:
        print("Telegram rejected the token:", error)
        return 1
    print(f"Token OK - your bot is @{bot['username']}")

    chat_id = find_chat_id(token)
    while chat_id is None:
        input(f"\nOpen Telegram, search for @{bot['username']}, press START (or send 'hi'),\n"
              "then come back here and press Enter... ")
        chat_id = find_chat_id(token)
    print("Found your chat ID:", chat_id)

    SECRETS.write_text(yaml.safe_dump({
        "telegram_bot_token": token,
        "telegram_chat_id": str(chat_id),
    }), encoding="utf-8")
    print(f"Saved to {SECRETS.relative_to(PROJECT)} (this file is git-ignored)")

    if enable_in_config():
        print("Turned on  telegram: true  in config.yaml")
    else:
        print("Could not find 'telegram: false' in config.yaml - set  telegram: true  yourself.")

    api(token, "sendMessage", chat_id=chat_id,
        text="Industrial Safety System: Telegram alerts are set up. "
             "You will receive a photo here for every HIGH-risk incident.")
    print("\nTest message sent - check your phone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
