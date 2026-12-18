"""CONTRADICTION_MAX_CHUNKS: how much of a document the conflict check looks at."""
import importlib

import pytest

from forge import config
from forge.core import retrieval
from forge.graph import analysis
from tests.test_review_followups import _fake_scroll


def _reload_with(monkeypatch, **env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    try:
        importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize("value", ["abc", "0", "-2", "1.5"])
def test_a_bad_value_names_the_setting(monkeypatch, value):
    with pytest.raises(ValueError, match="CONTRADICTION_MAX_CHUNKS"):
        _reload_with(monkeypatch, CONTRADICTION_MAX_CHUNKS=value)


def test_default_is_eight_and_a_good_value_is_read(monkeypatch):
    monkeypatch.delenv("CONTRADICTION_MAX_CHUNKS", raising=False)
    try:
        importlib.reload(config)
        assert config.CONTRADICTION_MAX_CHUNKS == 8
        monkeypatch.setenv("CONTRADICTION_MAX_CHUNKS", "40")
        importlib.reload(config)
        assert config.CONTRADICTION_MAX_CHUNKS == 40
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def _wire(monkeypatch, total: int):
    """A document of *total* chunks whose neighbours are more similar the later the chunk is."""
    _fake_scroll(monkeypatch, total=total)
    searched: list[int] = []
    judged: list[list] = []

    async def search(query, **kwargs):
        i = round(kwargs["vector"][0])
        searched.append(i)
        return [{"id": f"other-{i}-{k}", "text": f"other {i}", "score": 0.6 + i * 0.005 - k * 0.0001,
                 "document_id": "other"} for k in range(4)]

    async def check_pairs(engine, pairs, stale):
        judged.append(pairs)
        return []

    monkeypatch.setattr(retrieval, "hybrid_search", search)
    monkeypatch.setattr(analysis, "_check_pairs", check_pairs)
    return searched, judged


@pytest.mark.asyncio
async def test_the_setting_decides_how_many_chunks_are_searched(monkeypatch):
    searched, _ = _wire(monkeypatch, total=30)
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 8)
    await analysis.check_document_contradictions(None, "doc")
    assert sorted(searched) == list(range(8))

    searched.clear()
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 30)
    await analysis.check_document_contradictions(None, "doc")
    assert sorted(searched) == list(range(30))


@pytest.mark.asyncio
async def test_an_explicit_argument_beats_the_setting(monkeypatch):
    searched, _ = _wire(monkeypatch, total=30)
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 30)
    await analysis.check_document_contradictions(None, "doc", max_chunks=3)
    assert sorted(searched) == [0, 1, 2]


@pytest.mark.asyncio
async def test_more_chunks_do_not_mean_more_model_calls(monkeypatch):
    _, judged = _wire(monkeypatch, total=60)
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 60)
    await analysis.check_document_contradictions(None, "doc")
    assert len(judged[0]) == 12


@pytest.mark.asyncio
async def test_a_conflict_late_in_the_document_is_now_reached(monkeypatch):
    _, judged = _wire(monkeypatch, total=30)
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 8)
    await analysis.check_document_contradictions(None, "doc")
    early = {a["payload"]["chunk_index"] for a, _ in judged[0]}
    monkeypatch.setattr(config, "CONTRADICTION_MAX_CHUNKS", 30)
    await analysis.check_document_contradictions(None, "doc")
    wide = {a["payload"]["chunk_index"] for a, _ in judged[1]}
    assert max(early) < 8 and max(wide) >= 20
