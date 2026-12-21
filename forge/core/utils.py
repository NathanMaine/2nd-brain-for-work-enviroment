"""Shared utility functions."""
import json
import re
import hashlib
from datetime import datetime

import forge.config as config


def ai_headers() -> dict[str, str]:
    """Authentication headers for calls to the configured model endpoints.

    Empty when no ``AI_API_KEY`` is set.  ``Authorization`` carries
    ``Bearer <key>``; any other ``AI_AUTH_HEADER`` carries the raw key.
    """
    key = config.AI_API_KEY.strip()
    if not key:
        return {}
    header = config.AI_AUTH_HEADER.strip() or "Authorization"
    if header.lower() == "authorization":
        return {header: f"Bearer {key}"}
    return {header: key}


def slugify(text: str) -> str:
    """Convert text to a URL-friendly slug.

    Lowercases, strips non-alphanumeric characters (except hyphens),
    collapses consecutive hyphens, and trims leading/trailing hyphens.
    """
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text)
    text = text.strip("-")
    return text


def content_hash(text: str) -> str:
    """Return the SHA-256 hex digest of the given text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_iso() -> str:
    """Return the current datetime as an ISO 8601 string."""
    return datetime.now().isoformat()


def human_size(nbytes: int | float) -> str:
    """Convert a byte count into a human-readable string (e.g. '1.5 GB').

    Uses binary-style thresholds (1024) with decimal labels.
    """
    if nbytes < 0:
        raise ValueError("Byte count must be non-negative")
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(nbytes)} B"
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024.0
    # Should never reach here, but just in case
    return f"{nbytes:.1f} TB"


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in the given text.

    Uses the heuristic of ~0.75 tokens per character / ~1.33 tokens per word.
    More precisely: split on whitespace, count words, multiply by 1.33.
    """
    if not text or not text.strip():
        return 0
    words = text.split()
    return max(1, int(len(words) * 1.33))


def readable_text(value) -> str:
    """A decoded JSON value as plain text, with every key and string kept.

    Unlike json.dumps, newlines and quotes stay as they are, so the text is
    searchable and the redaction patterns still match. Nested keys are written
    as paths (``before.limit``, ``2.name``) so each value keeps its owner.
    """
    return "\n".join(_fields(value, ""))


def _fields(value, path: str):
    """Yield the ``path: value`` lines of *value*."""
    if isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value):
        value = dict(enumerate(value, 1))
    if not isinstance(value, dict) or not value:
        if isinstance(value, list):
            text = "\n".join(readable_text(item) for item in value)
        else:
            text = value if isinstance(value, str) else json.dumps(value)
        yield f"{path}: {text}" if path else text
        return
    for key, item in value.items():
        yield from _fields(item, f"{path}.{key}" if path else str(key))
