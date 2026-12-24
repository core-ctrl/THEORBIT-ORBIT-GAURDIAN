import uuid
import os
import smtplib
import threading
from datetime import datetime, timezone
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, Any, List, Optional
from app.schemas.models import AlertNotification


class AlertDispatcher:
    """
    Real-Time Alert Dispatcher for Orbit Guardian.
    Dispatches instant notifications via:
    - In-App Alert Banners (stored in-memory for SSE / WebSocket broadcast)
    - Automated Email Dispatch (real SMTP if configured, simulated otherwise)
    - Security Incident Logs (in-memory ring buffer, last 50 alerts)

    Environment Variables for real SMTP dispatch:
      ALERT_EMAIL_TO    = recipient email address
      ALERT_SMTP_HOST   = SMTP server hostname (e.g. smtp.gmail.com)
      ALERT_SMTP_PORT   = SMTP port (default: 587)
      ALERT_SMTP_USER   = SMTP username / login email
      ALERT_SMTP_PASS   = SMTP password or app password
    """

    _recent_alerts: List[Dict[str, Any]] = []

    # ---------------------------------------------------------------
    # Internal: Real SMTP Dispatch (runs in background thread)
    # ---------------------------------------------------------------
    @classmethod
    def _send_smtp_email(
        cls,
        subject: str,
        body: str,
        to_email: str,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_pass: str,
    ) -> bool:
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = smtp_user
            msg["To"] = to_email
            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                server.ehlo()
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.sendmail(smtp_user, to_email, msg.as_string())
            return True
        except Exception as exc:
            print(f"[AlertDispatcher] SMTP dispatch failed: {exc}")
            return False

    # ---------------------------------------------------------------
    # Public: Dispatch Alert (main entry point)
    # ---------------------------------------------------------------
    @classmethod
    def dispatch_alert(
        cls,
        threat_level: str,
        title: str,
        message: str,
        attacker_ip: str,
        targeted_endpoint: str,
        mitigation_steps: List[str],
    ) -> Dict[str, Any]:
        alert_id = f"sec-alert-{uuid.uuid4().hex[:8]}"
        now_iso = datetime.now(timezone.utc).isoformat()

        # ---- Read SMTP config from environment ----
        smtp_host = os.getenv("ALERT_SMTP_HOST", "")
        smtp_port = int(os.getenv("ALERT_SMTP_PORT", "587"))
        smtp_user = os.getenv("ALERT_SMTP_USER", "")
        smtp_pass = os.getenv("ALERT_SMTP_PASS", "")
        email_to = os.getenv("ALERT_EMAIL_TO", "sre-alerts@orbit.internal")

        steps_text = "\n".join([f"- {step}" for step in mitigation_steps])
        email_subject = f"[ORBIT GUARDIAN {threat_level}] {title}"
        email_body = (
            f"Orbit Guardian Security Sentinel Alert\n"
            f"Timestamp: {now_iso}\n"
            f"Threat Level: {threat_level}\n"
            f"Attacker / Client IP: {attacker_ip}\n"
            f"Target Endpoint: {targeted_endpoint}\n\n"
            f"Incident Summary:\n{message}\n\n"
            f"Immediate Actions Required (EM OFF / EM FIX CHEYALI):\n"
            f"{steps_text}\n\n"
            f"-- Orbit Autonomous Guardian"
        )

        # ---- Attempt real SMTP if configured ----
        smtp_configured = bool(smtp_host and smtp_user and smtp_pass)
        email_sent = False
        if smtp_configured:
            # Fire-and-forget in background thread so we never block the API
            thread = threading.Thread(
                target=cls._send_smtp_email,
                args=(email_subject, email_body, email_to, smtp_host, smtp_port, smtp_user, smtp_pass),
                daemon=True,
            )
            thread.start()
            email_sent = True  # Optimistically mark as sent (thread handles errors)

        alert_record = {
            "alert_id": alert_id,
            "timestamp": now_iso,
            "threat_level": threat_level,
            "title": title,
            "message": message,
            "attacker_ip": attacker_ip,
            "targeted_endpoint": targeted_endpoint,
            "mitigation_steps": mitigation_steps,
            "email_payload": {
                "to": email_to,
                "subject": email_subject,
                "body": email_body,
                "sent": email_sent,
                "smtp_configured": smtp_configured,
                "mode": "real_smtp" if smtp_configured else "simulated",
            },
            "in_app_banner": {
                "visible": True,
                "urgency": "critical" if threat_level in ["CRITICAL", "HIGH"] else "warning",
                "display_text": f"[{threat_level}] {title} from IP {attacker_ip}",
            },
        }

        # Ring buffer: keep last 50 alerts
        cls._recent_alerts.insert(0, alert_record)
        if len(cls._recent_alerts) > 50:
            cls._recent_alerts.pop()

        return alert_record

    # ---------------------------------------------------------------
    # Public: Get Recent Alerts
    # ---------------------------------------------------------------
    @classmethod
    def get_recent_alerts(cls, limit: int = 10) -> List[Dict[str, Any]]:
        return cls._recent_alerts[:limit]

    # ---------------------------------------------------------------
    # Public: Clear Alert Log
    # ---------------------------------------------------------------
    @classmethod
    def clear_alerts(cls) -> int:
        """Clears the in-memory alert ring buffer. Returns count of cleared alerts."""
        count = len(cls._recent_alerts)
        cls._recent_alerts.clear()
        return count
