"""Startup: Qdrant collection creation with retry."""
from unittest.mock import MagicMock

import pytest

from forge.api.main import _ensure_collection_with_retry
from forge.core import qdrant_client


class _Qc:
    CollectionDimensionMismatch = qdrant_client.CollectionDimensionMismatch

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def ensure_collection(self, dim):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


@pytest.mark.asyncio
async def test_retries_until_qdrant_is_up():
    qc = _Qc([ConnectionError("starting"), ConnectionError("starting"), "created"])
    assert await _ensure_collection_with_retry(qc, attempts=5, delay=0) == "created"
    assert qc.calls == 3


@pytest.mark.asyncio
async def test_gives_up_after_attempts():
    qc = _Qc([ConnectionError("down")] * 3)
    assert await _ensure_collection_with_retry(qc, attempts=3, delay=0) == "unavailable"


@pytest.mark.asyncio
async def test_dimension_mismatch_not_retried():
    qc = _Qc([qdrant_client.CollectionDimensionMismatch("768 vs 2560"), "created"])
    assert await _ensure_collection_with_retry(qc, attempts=5, delay=0) == "dimension_mismatch"
    assert qc.calls == 1
