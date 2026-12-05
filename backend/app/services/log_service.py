from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.orm import Session

from app.database import session_scope
from app.models import ProcessingLog
from app.security.secrets import redact_secrets

logger = logging.getLogger("vietdub")


def add_processing_log(
    stage: str,
    message: str,
    level: str = "INFO",
    project_id: Optional[str] = None,
    job_id: Optional[str] = None,
    db: Optional[Session] = None,
) -> None:
    safe_message = redact_secrets(message)
    lvl = level.upper()
    if lvl == "ERROR":
        logger.error("[%s] %s", stage, safe_message)
    elif lvl == "WARNING":
        logger.warning("[%s] %s", stage, safe_message)
    else:
        logger.info("[%s] %s", stage, safe_message)

    try:
        row = ProcessingLog(
            project_id=project_id,
            job_id=job_id,
            stage=stage,
            level=lvl,
            message=safe_message,
        )
        if db is not None:
            db.add(row)
            return
        with session_scope() as own_db:
            own_db.add(row)
    except Exception as exc:
        logger.warning("Failed to persist processing log: %s", exc)
