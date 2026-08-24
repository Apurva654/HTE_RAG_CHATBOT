"""SMTP email helpers for account recovery."""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage


class EmailConfigurationError(RuntimeError):
    """Raised when password recovery email settings are incomplete."""


def is_password_reset_email_configured() -> bool:
    host = os.getenv("SMTP_HOST", "").strip()
    username = os.getenv("SMTP_USERNAME", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    sender = os.getenv("SMTP_FROM", username).strip()
    return bool(host and sender and (not username or password))


def send_password_reset_otp(recipient: str, otp: str) -> None:
    send_smtp_message(
        recipient=recipient,
        subject="GR-SAARTHI password reset verification code",
        body=(
            "Your GR-SAARTHI password reset verification code is:\n\n"
            f"{otp}\n\n"
            "This code expires in 10 minutes. If you did not request this reset, "
            "you can safely ignore this email."
        ),
    )


def send_password_reset_test_email(recipient: str) -> None:
    send_smtp_message(
        recipient=recipient,
        subject="GR-SAARTHI email delivery test",
        body=(
            "This is a GR-SAARTHI password recovery email delivery test.\n\n"
            "If you received this message, SMTP is configured correctly."
        ),
    )


def send_smtp_message(recipient: str, subject: str, body: str) -> None:
    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "587") or "587")
    username = os.getenv("SMTP_USERNAME", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    sender = os.getenv("SMTP_FROM", username).strip()
    use_tls = os.getenv("SMTP_USE_TLS", "true").strip().lower() not in {"0", "false", "no"}

    if not host or not sender:
        raise EmailConfigurationError("SMTP settings are not configured.")
    if username and not password:
        raise EmailConfigurationError("SMTP password is not configured.")

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = recipient
    message.set_content(body)

    if port == 465:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(host, port, context=context, timeout=20) as smtp:
            if username:
                smtp.login(username, password)
            smtp.send_message(message)
        return

    with smtplib.SMTP(host, port, timeout=20) as smtp:
        if use_tls:
            smtp.starttls(context=ssl.create_default_context())
        if username:
            smtp.login(username, password)
        smtp.send_message(message)
