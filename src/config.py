import os

from dotenv import load_dotenv

load_dotenv()

SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_APP_PASSWORD = os.getenv("SENDER_APP_PASSWORD")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL")

_REQUIRED = {
    "SENDER_EMAIL": SENDER_EMAIL,
    "SENDER_APP_PASSWORD": SENDER_APP_PASSWORD,
    "RECEIVER_EMAIL": RECEIVER_EMAIL,
}

_missing = [name for name, value in _REQUIRED.items() if not value]
if _missing:
    raise EnvironmentError(
        f"Missing required environment variable(s): {', '.join(_missing)}. "
        "Copy .env.example to .env and fill in the values."
    )
