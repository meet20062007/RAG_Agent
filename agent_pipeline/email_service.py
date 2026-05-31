from __future__ import annotations

import smtplib
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from uuid import uuid4

from .config import Settings


@dataclass
class EmailDeliveryResult:
    mode: str
    recipient: str
    subject: str
    status: str
    location: str | None = None


class EmailService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def deliver(self, recipient: str, subject: str, body: str) -> EmailDeliveryResult:
        mode = self.settings.email_delivery_mode.lower().strip()
        if mode == "smtp":
            return self._send_smtp(recipient, subject, body)
        return self._write_outbox(recipient, subject, body)

    def _write_outbox(self, recipient: str, subject: str, body: str) -> EmailDeliveryResult:
        self.settings.outbox_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        safe_id = uuid4().hex[:8]
        path = self.settings.outbox_dir / f"{timestamp}-{safe_id}.eml"
        message = self._build_message(recipient, subject, body)
        path.write_text(message.as_string(), encoding="utf-8")
        return EmailDeliveryResult(
            mode="outbox",
            recipient=recipient,
            subject=subject,
            status="written",
            location=str(path),
        )

    def _send_smtp(self, recipient: str, subject: str, body: str) -> EmailDeliveryResult:
        if not self.settings.smtp_host:
            raise ValueError("SMTP_HOST is required when EMAIL_DELIVERY_MODE=smtp")

        message = self._build_message(recipient, subject, body)
        with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=30) as server:
            if self.settings.smtp_use_tls:
                server.starttls()
            if self.settings.smtp_username and self.settings.smtp_password:
                server.login(self.settings.smtp_username, self.settings.smtp_password)
            server.send_message(message)

        return EmailDeliveryResult(
            mode="smtp",
            recipient=recipient,
            subject=subject,
            status="sent",
        )

    def _build_message(self, recipient: str, subject: str, body: str) -> EmailMessage:
        message = EmailMessage()
        message["From"] = self.settings.default_email_sender
        message["To"] = recipient
        message["Subject"] = subject
        message.set_content(body)
        return message
