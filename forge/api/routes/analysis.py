"""Analysis routes -- compare, judge, claim-level contradictions, folder sync."""
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

router = APIRouter(prefix="/api", tags=["analysis"])
logger = logging.getLogger(__name__)


class CompareRequest(BaseModel):
    a: str = Field(..., description="First entity (person, team, project, ...)")
    b: str = Field(..., description="Second entity")
    topic: str
    persist: bool = Field(False, description="Store the verdict as a graph edge")


class JudgeRequest(BaseModel):
    claim: str = Field(..., min_length=1)
    topic: Optional[str] = Field(None, description="Retrieve evidence for this instead of the claim")
    expert: Optional[str] = Field(None, description="Restrict evidence to one entity")
    limit: int = Field(6, ge=1, le=20)


class NoteRequest(BaseModel):
    text: str = Field(..., min_length=1)
    entity: str = Field(..., min_length=1, description="Who/what the note is about")
    entity_type: str = Field("concept", description="expert, project, team, system, customer, product, decision, concept")
    title: Optional[str] = None
    check_contradictions: Optional[bool] = None


class ScanRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    limit: int = Field(12, ge=2, le=30)
    max_pairs: int = Field(10, ge=1, le=40)


def _engine():
    from forge.api.main import get_graph_engine

    engine = get_graph_engine()
    if engine is None:
        raise HTTPException(status_code=503, detail="Graph engine not initialised")
    return engine


class ReviewRequest(BaseModel):
    question: str = Field(..., max_length=4000)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


@router.post("/review")
async def review_a_question(req: ReviewRequest):
    """Answer a question in review mode: draft, search from three angles, compare the source
    groups, challenge the draft, revise. Slower and costlier than a plain answer (up to
    ``REVIEW_MAX_CALLS`` model calls); see docs/REVIEW_MODE.md.
    """
    from forge.api.main import get_guardrails_engine
    from forge.core import review
    from forge.core.retrieval import RetrievalUnavailable

    question = req.question
    guardrails = get_guardrails_engine()
    if guardrails and guardrails.enabled:
        check = await guardrails.check_input(question)
        if not check["allowed"]:
            return JSONResponse(status_code=400, content={"error": check.get("reason") or "Input blocked by guardrails"})
        question = check["scrubbed_query"]
    try:
        result = await review.run_review(question)
    except RetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Search unavailable: {exc}")
    if result["status"] == "failed":
        return JSONResponse(status_code=502, content={
            "error": result["reason"], "failed_step": result["failed_step"]})
    return {**result, "text": review.format_review(result)}


@router.post("/compare")
async def compare(req: CompareRequest):
    """Compare two entities on a topic, with cited evidence from both sides."""
    from forge.graph.analysis import compare_entities

    return await compare_entities(req.a, req.b, req.topic, engine=_engine(), persist=req.persist)


@router.post("/judge")
async def judge(req: JudgeRequest):
    """Judge a claim against the knowledge base: supported / contradicted / insufficient."""
    from forge.graph.analysis import judge_claim

    return await judge_claim(req.claim, topic=req.topic, expert=req.expert, limit=req.limit)


@router.post("/contradictions/scan")
async def scan(req: ScanRequest):
    """Claim-level contradiction scan across documents for a topic (persists findings)."""
    from forge.core.retrieval import RetrievalUnavailable
    from forge.graph.analysis import ContradictionCheckIncomplete, scan_contradictions

    try:
        conflicts = await scan_contradictions(_engine(), req.topic, limit=req.limit, max_pairs=req.max_pairs)
    except RetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ContradictionCheckIncomplete as exc:
        if exc.unchecked == exc.total:
            raise HTTPException(status_code=503, detail=str(exc))
        return {"topic": req.topic, "conflicts": exc.conflicts, "count": len(exc.conflicts),
                "incomplete": True, "unchecked_pairs": exc.unchecked}
    return {"topic": req.topic, "conflicts": conflicts, "count": len(conflicts)}


@router.post("/ingest/note")
async def add_note(req: NoteRequest):
    """Add a note / update about an entity directly to the knowledge base."""
    from forge.ingest.notes import add_note as _add_note

    try:
        return await _add_note(
            _engine(), req.text, req.entity, entity_type=req.entity_type,
            title=req.title, check_contradictions=req.check_contradictions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/ingest/folder/sync")
async def sync_knowledge_folder(check_contradictions: Optional[bool] = None):
    """Run an incremental sync of the mounted knowledge folder now."""
    from forge.ingest.folder_sync import sync_folder

    return await sync_folder(_engine(), check_contradictions=check_contradictions)


@router.get("/ingest/folder/status")
async def knowledge_folder_status():
    """Summary of the last knowledge-folder sync in this process."""
    import forge.config as config
    from forge.ingest.folder_sync import _load_manifest, _pending, checks_state, last_summary

    manifest = _load_manifest(config.KNOWLEDGE_MANIFEST)
    return {
        "root": config.KNOWLEDGE_DIR,
        "interval_minutes": config.KNOWLEDGE_SYNC_MINUTES,
        "files_tracked": len(manifest.get("files", {})),
        "last_sync": manifest.get("last_sync"),
        "last_summary": last_summary(),
        "contradiction_checks": {**checks_state(), "pending": len(_pending(manifest.get("files", {})))},
    }
