"""Email notification action via SMTP."""

import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage

import cv2

from surfvision.actions.dispatcher import EventContext

logger = logging.getLogger(__name__)


class EmailAction:
    """Sends email notifications when events trigger."""

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        username: str,
        password: str,
        recipients: list[str],
    ):
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.recipients = recipients

    def __call__(self, ctx: EventContext) -> None:
        if not self.username or not self.password or not self.recipients:
            logger.debug("Email not configured, skipping")
            return

        try:
            msg = MIMEMultipart()
            msg["From"] = self.username
            msg["To"] = ", ".join(self.recipients)
            msg["Subject"] = f"SurfVision Alert: {ctx.rule_name}"

            body = ctx.summary_text()
            msg.attach(MIMEText(body, "plain"))

            # Attach frame if available
            if ctx.frame is not None:
                _, buffer = cv2.imencode(".jpg", ctx.frame)
                img = MIMEImage(buffer.tobytes(), name="surfvision.jpg")
                msg.attach(img)

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                server.starttls()
                server.login(self.username, self.password)
                server.sendmail(self.username, self.recipients, msg.as_string())

            logger.info("Email sent to %s: %s", self.recipients, ctx.rule_name)
        except Exception:
            logger.exception("Failed to send email")
