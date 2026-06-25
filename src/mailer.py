"""
Email alert sending for the home security system.

recognize.py calls send_alert() when it confirms an "Unknown" intruder or
a known person's "door unlock" event. Alerts are sent via Gmail's SMTP
server using credentials loaded from .env (see src/config.py) - nothing
is ever hardcoded here.
"""

import smtplib
from email.mime.text import MIMEText

from src.config import RECEIVER_EMAIL, SENDER_APP_PASSWORD, SENDER_EMAIL

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465


def _build_message(event_type, name=None):
    """Build the subject/body for a given event type, or raise ValueError
    for anything we don't recognize."""
    if event_type == "intruder":
        subject = "Intruder Alert"
        body = "Intruder detected"
    elif event_type == "door_unlocked":
        subject = "Door Unlocked"
        body = f"Door unlocked for {name}"
    else:
        raise ValueError(f"Unknown event_type: {event_type}")

    message = MIMEText(body)
    message["Subject"] = subject
    message["From"] = SENDER_EMAIL
    message["To"] = RECEIVER_EMAIL
    return message


def send_alert(event_type, name=None):
    """
    Send an email alert for a security event.

    event_type: "intruder" or "door_unlocked"
    name: person's name, only used for "door_unlocked"

    Note: SENDER_APP_PASSWORD must be a Gmail App Password, not your real
    account password. Generate one at Google Account > Security > App
    Passwords - this requires 2-Step Verification to be enabled on the
    sending account.
    """
    try:
        message = _build_message(event_type, name)
    except ValueError as exc:
        print(f"[mailer] {exc}")
        return

    try:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as server:
            server.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
            server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, message.as_string())
        print(f"[mailer] Sent '{message['Subject']}' alert email.")
    except Exception as exc:
        # Don't let a failed send (e.g. no internet) crash the recognition loop.
        print(f"[mailer] Failed to send alert email: {exc}")
