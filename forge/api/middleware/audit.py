"""Query audit logging middleware -- writes JSONL to data/logs/audit.jsonl."""
import json
import logging
import os
import re
import time
from datetime import datetime, UTC

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from forge.config import LOG_DIR

logger = logging.getLogger(__name__)

_AUDIT_FILE = os.path.join(LOG_DIR, "audit.jsonl")


class AuditMiddleware(BaseHTTPMiddleware):
    """Logs every request as a JSONL line for audit and debugging."""

    async def dispatch(self, request: Request, call_next) -> Response:
        start = time.monotonic()
        response: Response | None = None
        error: str | None = None

        try:
            response = await call_next(request)
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            elapsed_ms = round((time.monotonic() - start) * 1000, 2)
            status = response.status_code if response else 500

            entry = {
                "timestamp": datetime.now(UTC).isoformat(),
                "method": request.method,
                "path": str(request.url.path),
                "query": _redact_query(str(request.url.query)) if request.url.query else None,
                "status": status,
                "elapsed_ms": elapsed_ms,
                "client": request.client.host if request.client else None,
                "error": error,
            }

            _write_audit(entry)

        return response


_SECRET_PARAMS = re.compile(r"(?i)(^|&)(token|api_key|access_token)=[^&]*")


def _redact_query(query: str) -> str:
    """Mask credential-like query parameters (e.g. the SSE ``?token=``)."""
    return _SECRET_PARAMS.sub(lambda m: f"{m.group(1)}{m.group(2)}=***", query)


def _write_audit(entry: dict) -> None:
    """Append an audit entry to the JSONL log file."""
    try:
        os.makedirs(os.path.dirname(_AUDIT_FILE), exist_ok=True)
        with open(_AUDIT_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:  # an audit failure must never turn a good request into an error
        logger.warning("Failed to write audit log", exc_info=True)
