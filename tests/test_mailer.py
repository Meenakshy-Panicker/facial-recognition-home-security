"""
Tests for src/mailer.py.

These verify send_alert() builds the correct subject/body for each event
type and attempts to send via smtplib.SMTP_SSL - without ever opening a
real network connection or needing real Gmail credentials.

src/config.py raises at import time if SENDER_EMAIL / SENDER_APP_PASSWORD
/ RECEIVER_EMAIL aren't set, so we set dummy env vars *before* importing
src.mailer (which imports src.config).
"""

import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("SENDER_EMAIL", "sender@example.com")
os.environ.setdefault("SENDER_APP_PASSWORD", "dummy-app-password")
os.environ.setdefault("RECEIVER_EMAIL", "receiver@example.com")

from src.mailer import send_alert  # noqa: E402  (must come after env setup above)


class TestSendAlert(unittest.TestCase):
    @patch("src.mailer.smtplib.SMTP_SSL")
    def test_intruder_alert_builds_correct_subject_and_body(self, mock_smtp_ssl):
        mock_server = MagicMock()
        mock_smtp_ssl.return_value.__enter__.return_value = mock_server

        send_alert("intruder")

        mock_server.sendmail.assert_called_once()
        from_addr, to_addr, message_text = mock_server.sendmail.call_args[0]

        self.assertEqual(from_addr, "sender@example.com")
        self.assertEqual(to_addr, "receiver@example.com")
        self.assertIn("Subject: Intruder Alert", message_text)
        self.assertIn("Intruder detected", message_text)

    @patch("src.mailer.smtplib.SMTP_SSL")
    def test_door_unlocked_alert_builds_correct_subject_and_body(self, mock_smtp_ssl):
        mock_server = MagicMock()
        mock_smtp_ssl.return_value.__enter__.return_value = mock_server

        send_alert("door_unlocked", name="Meenakshy")

        mock_server.sendmail.assert_called_once()
        _, _, message_text = mock_server.sendmail.call_args[0]

        self.assertIn("Subject: Door Unlocked", message_text)
        self.assertIn("Door unlocked for Meenakshy", message_text)

    @patch("src.mailer.smtplib.SMTP_SSL")
    def test_uses_credentials_from_config(self, mock_smtp_ssl):
        mock_server = MagicMock()
        mock_smtp_ssl.return_value.__enter__.return_value = mock_server

        send_alert("intruder")

        mock_server.login.assert_called_once_with("sender@example.com", "dummy-app-password")
        mock_smtp_ssl.assert_called_once_with("smtp.gmail.com", 465)

    @patch("src.mailer.smtplib.SMTP_SSL")
    def test_smtp_failure_is_caught_and_does_not_raise(self, mock_smtp_ssl):
        mock_smtp_ssl.side_effect = OSError("network unreachable")

        # Should not raise - a failed send must be logged, not crash the caller.
        send_alert("intruder")

    @patch("src.mailer.smtplib.SMTP_SSL")
    def test_unknown_event_type_does_not_send_or_raise(self, mock_smtp_ssl):
        send_alert("something_else")

        mock_smtp_ssl.assert_not_called()


if __name__ == "__main__":
    unittest.main()
