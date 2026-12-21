"""OpenAI-compatible proxy with auto-RAG + guardrails + provenance.

POST /v1/chat/completions -- auto-injects retrieved context, applies
guardrails, adds provenance, and routes to the configured chat model.

GET /v1/models -- lists available models.

Backend: any OpenAI-compatible chat API (hosted, or llama-server) via forge.core.llm_client.

Supports X-NeuralForge-Bypass header to skip RAG injection.
Supports streaming and non-streaming responses.
"""
import asyncio
import json
import logging
import time
import uuid

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from forge.core import llm_client
from forge.ingest.pii_scrubber import redact
from forge import config
from forge.config import LLM_MODEL
from forge.guardrails.actions import sources_footer, strip_sources

router = APIRouter(tags=["proxy"])
logger = logging.getLogger(__name__)

# Bypass header name
_BYPASS_HEADER = "x-neuralforge-bypass"


@router.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    return {
        "object": "list",
        "data": [
            {
                "id": LLM_MODEL,
                "object": "model",
                "created": 1700000000,
                "owned_by": "neuralforge",
                "permission": [],
            },
        ],
    }


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    x_neuralforge_bypass: str | None = Header(None, alias="x-neuralforge-bypass"),
    x_neuralforge_review: str | None = Header(None, alias="x-neuralforge-review"),
):
    """OpenAI-compatible chat completion with auto-RAG + guardrails.

    When X-NeuralForge-Bypass is set to any truthy value, the request
    is forwarded directly to the LLM without context injection or guardrails.
    When X-NeuralForge-Review is set to a truthy value, the question is answered in review
    mode (see forge/core/review.py): slower, up to REVIEW_MAX_CALLS model calls, and the
    reply shows its steps below the answer.
    """
    parsed = await _parse_chat_request(request)
    if isinstance(parsed, JSONResponse):
        return parsed
    messages, stream, max_tokens, temperature = parsed

    bypass = _is_on(x_neuralforge_bypass)

    # --- Audit log ---
    _log_proxy_request(messages, stream=stream, bypass=bypass)

    if bypass:
        # Direct passthrough to the LLM
        return await _passthrough(messages, stream, max_tokens, temperature)

    # --- Auto-RAG pipeline ---
    # Unchanged unless PII_REDACTION is on; then everything below (retrieval, the
    # model, the output rails) sees only the redacted copies.
    outbound = [_without_sources(_redact(m)) for m in messages]
    user_query = _last_user_text(outbound)

    from forge.api.main import get_guardrails_engine
    guardrails = get_guardrails_engine()

    if not user_query:
        # No user text -- just forward
        return await _passthrough(outbound, stream, max_tokens, temperature)

    # --- Input guardrails ---
    input_check = {"allowed": True, "reason": None, "scrubbed_query": user_query}

    if guardrails and guardrails.enabled:
        input_check = await guardrails.check_input(user_query)
        if not input_check["allowed"]:
            return _blocked_response(input_check.get("reason", "Input blocked by guardrails"))

    effective_query = input_check["scrubbed_query"]

    if _is_on(x_neuralforge_review):
        return await _review_response(str(effective_query), guardrails, stream)

    # --- Retrieve context (single hybrid retrieval, reranked) ---
    from forge.core.retrieval import RetrievalUnavailable
    try:
        context_text, experts_referenced, chunks_used = await _retrieve_context(effective_query)
    except RetrievalUnavailable as exc:
        # Answering now would be answering without the documents.
        logger.error("Retrieval unavailable, refusing to answer: %s", exc)
        return _retrieval_error_response()

    # --- Generate ---
    augmented_messages = _with_context(outbound, context_text)
    if stream:
        return await _stream_response(augmented_messages, max_tokens,
                                      footer=sources_footer(chunks_used))

    result = await llm_client.chat_completion(
        augmented_messages, max_tokens=max_tokens, temperature=temperature
    )
    if result is None:
        return _llm_error_response()

    return await _finish_answer(
        result, effective_query, guardrails, chunks_used, experts_referenced, context_text)


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _is_on(header: str | None) -> bool:
    """Whether a flag header such as X-NeuralForge-Bypass is set to a truthy value."""
    return bool(header) and header.lower() in ("true", "1", "yes")


async def _parse_chat_request(request: Request):
    """The (messages, stream, max_tokens, temperature) of a chat request, or a 400 response."""
    try:
        body = await request.json()
    except (ValueError, RecursionError):  # malformed JSON, bytes that are not UTF-8, or nesting past the recursion limit
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
        )

    messages = body.get("messages", []) if isinstance(body, dict) else None
    if not messages:
        return _bad_request("messages is required")
    if not _valid_messages(messages):
        return _bad_request("each message must be an object whose content is a string, a list of parts or null")

    return messages, body.get("stream", False), body.get("max_tokens", 1000), body.get("temperature", 0.7)


async def _passthrough(messages: list[dict], stream: bool, max_tokens, temperature):
    """Send *messages* to the model unchanged: no retrieval, no guardrails."""
    if stream:
        return await _stream_response(messages, max_tokens)
    result = await llm_client.chat_completion(
        messages, max_tokens=max_tokens, temperature=temperature
    )
    if result is None:
        return _llm_error_response()
    return JSONResponse(content=result)


def _last_user_text(messages: list[dict]) -> str:
    """The text of the most recent user message, or "" when there is none."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _text_of(msg.get("content"))
    return ""


async def _retrieve_context(query: str) -> tuple[str, list, list[dict]]:
    """Retrieve and assemble the context for *query*.

    Returns ``(context_text, experts_referenced, chunks_used)``. Raises
    :class:`RetrievalUnavailable` when search could not run at all. Any other failure is logged and
    leaves the model with no documents, so there is nothing to cite.
    """
    from forge.core.retrieval import RetrievalUnavailable, hybrid_search, newest_first

    context_text = ""
    experts_referenced: list = []
    chunks_used: list[dict] = []
    try:
        from forge.api.main import get_graph_engine
        from forge.layers.engine import chunks_in_context, get_context

        engine = get_graph_engine()
        chunks_used = newest_first(await hybrid_search(
            query, limit=config.CHAT_PASSAGES, per_document=config.CHAT_MAX_PER_DOCUMENT, strict=True,
            interactive=True))

        async def _search_fn(q, limit=10, expert=None):
            return chunks_used[:limit]

        ctx = await get_context(
            query=query,
            # about 350 tokens a passage plus the identity and graph layers; never less than the old 4000
            max_tokens=max(4000, 800 + 400 * config.CHAT_PASSAGES),
            passages=config.CHAT_PASSAGES,
            max_layer=2,
            compress_chunks=False,
            graph_engine=engine,
            search_fn=_search_fn,
        )
        context_text = ctx.as_text()
        experts_referenced = ctx.experts_referenced
        # Only passages that reached the model count as sources (the budget cuts the rest).
        chunks_used = chunks_in_context(chunks_used, context_text)
    except RetrievalUnavailable:
        raise
    except Exception:
        logger.warning("Context retrieval failed (non-fatal)", exc_info=True)
        chunks_used = []  # the model gets no documents, so there is nothing to cite
    return context_text, experts_referenced, chunks_used


def _with_context(messages: list[dict], context_text: str) -> list[dict]:
    """*messages* with the context inserted as a system message after any leading system messages."""
    augmented = list(messages)
    if context_text:
        insert_idx = 0
        for i, msg in enumerate(augmented):
            if msg.get("role") == "system":
                insert_idx = i + 1
            else:
                break
        augmented.insert(insert_idx, {"role": "system", "content": context_text})
    return augmented


async def _finish_answer(result: dict, query: str, guardrails, chunks_used: list[dict],
                         experts_referenced: list, context_text: str):
    """Apply the output rails and the sources list to a model *result*, and add the provenance."""
    # --- Output guardrails ---
    response_text = ""
    try:
        response_text = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        pass

    if chunks_used and response_text:
        # A model that copied the list from the history would print it twice.
        clean = strip_sources(response_text)
        if clean != response_text:
            response_text = result["choices"][0]["message"]["content"] = clean

    if guardrails and guardrails.enabled and response_text:
        output_check = await guardrails.check_output(
            query, response_text, context={"chunks": chunks_used}
        )
        if not output_check["allowed"]:
            return _blocked_response("Output blocked by guardrails")
        # Use the potentially modified response
        if output_check.get("response") != response_text:
            result["choices"][0]["message"]["content"] = output_check["response"]
    elif response_text and chunks_used:
        # Guardrails off: the output rails (which add the list) did not run.
        result["choices"][0]["message"]["content"] = response_text + sources_footer(chunks_used)

    # --- Add provenance metadata ---
    if experts_referenced or chunks_used:
        result["neuralforge_provenance"] = {
            "experts_referenced": experts_referenced,
            "context_injected": bool(context_text),
            "guardrails_applied": guardrails.enabled if guardrails else False,
            "sources": [
                {
                    "expert": c.get("expert", ""),
                    "title": c.get("title", ""),
                    "source": c.get("source", ""),
                    "superseded": bool(c.get("superseded")),
                    "chunk_id": c.get("id"),
                    "rerank_score": c.get("rerank_score"),
                }
                for c in chunks_used
            ],
        }

    return JSONResponse(content=result)


async def _stream_response(messages: list[dict], max_tokens: int, footer: str = ""):
    """Stream SSE chunks from the LLM.

    *footer* (the source list) is sent as one last content chunk, just before
    the chunk that carries ``finish_reason``.

    Output rails are not applied to streamed responses (the full text is
    not available until the stream ends); input rails and context
    injection still apply.
    """
    chunks = llm_client.stream_completion(messages, max_tokens=max_tokens).__aiter__()
    # Wait for the first chunk so a failed request is an HTTP error, not a 200.
    try:
        first = await chunks.__anext__()
    except StopAsyncIteration:
        first = None
    except Exception:
        logger.exception("Streaming error")
        return _llm_error_response()

    def _footer_chunk() -> str:
        base = first if isinstance(first, dict) else {}
        event = {
            "id": base.get("id") or "chatcmpl-sources", "object": "chat.completion.chunk",
            "created": base.get("created") or int(time.time()), "model": base.get("model") or LLM_MODEL,
            "choices": [{"index": 0, "delta": {"content": footer}, "finish_reason": None}],
        }
        return f"data: {json.dumps(event)}\n\n"

    def _text(chunk) -> str:
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        delta = choices[0].get("delta") if choices and isinstance(choices[0], dict) else None
        content = delta.get("content") if isinstance(delta, dict) else None
        return content if isinstance(content, str) else ""

    def _finishes(chunk) -> bool:
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        return bool(choices and isinstance(choices[0], dict) and choices[0].get("finish_reason"))

    async def _all():
        if first is not None:
            yield first
            async for chunk in chunks:
                yield chunk

    async def _generate():
        pending = footer
        answered = False  # the list only follows an answer that has some text
        try:
            async for chunk in _all():
                answered = answered or bool(_text(chunk).strip())
                if pending and _finishes(chunk):
                    if answered:
                        yield _footer_chunk()
                    pending = ""
                yield f"data: {json.dumps(chunk)}\n\n"
            if pending and answered:
                yield _footer_chunk()
            yield "data: [DONE]\n\n"
        except Exception:
            logger.exception("Streaming error")
            error_chunk = {
                "error": {"message": "LLM stream failed before the answer was complete",
                          "type": "server_error"},
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


_KEEPALIVE_SECONDS = 15.0


async def _run_review(query: str, guardrails):
    """Run a review and the output rails. Returns ``(result, None)`` or ``(None, error response)``."""
    from forge.core import review
    from forge.core.retrieval import RetrievalUnavailable

    try:
        result = await review.run_review(query)
    except RetrievalUnavailable as exc:
        logger.error("Retrieval unavailable, refusing to review: %s", exc)
        return None, _retrieval_error_response()
    if result["status"] == "failed":
        logger.error("Review failed in the %s step: %s", result["failed_step"], result["reason"])
        return None, _llm_error_response()
    if guardrails and guardrails.enabled:
        checked = await guardrails.check_output(query, result["answer"])
        if not checked["allowed"]:
            return None, _blocked_response("Output blocked by guardrails")
        result = {**result, "answer": checked["response"]}
    return result, None


async def _review_response(query: str, guardrails, stream: bool):
    """Answer *query* in review mode; the reply is the answer, the review steps, then the sources."""
    from forge.core import review

    created, ident = int(time.time()), f"chatcmpl-review-{uuid.uuid4().hex[:8]}"
    if stream:
        def _event(delta, finish=None):
            return "data: " + json.dumps({"id": ident, "object": "chat.completion.chunk", "created": created,
                                          "model": LLM_MODEL,
                                          "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

        async def _generate():
            # A review takes minutes; comment lines keep clients and proxies from timing out.
            task = asyncio.ensure_future(_run_review(query, guardrails))
            try:
                while not task.done():
                    await asyncio.wait({task}, timeout=_KEEPALIVE_SECONDS)
                    if not task.done():
                        yield ": keepalive\n\n"
                result, error = task.result()
            except Exception:
                logger.exception("Review stream failed")
                result, error = None, _llm_error_response()
            finally:
                if not task.done():
                    task.cancel()
            if error is not None:
                message = json.loads(error.body).get("error", {}).get("message", "Review failed")
                yield "data: " + json.dumps({"error": {"message": message, "type": "server_error"}}) + "\n\n"
                return
            yield _event({"role": "assistant", "content": review.format_review(result)})
            yield _event({}, "stop")
            yield "data: [DONE]\n\n"
        return StreamingResponse(_generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "Connection": "keep-alive"})

    result, error = await _run_review(query, guardrails)
    if error is not None:
        return error
    return JSONResponse(content={
        "id": ident, "object": "chat.completion", "created": created, "model": LLM_MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": review.format_review(result)},
                     "finish_reason": "stop"}],
        "neuralforge_review": result,
        "neuralforge_provenance": {
            "experts_referenced": sorted({s["expert"] for s in result["sources"] if s["expert"]}),
            "context_injected": True,
            "guardrails_applied": bool(guardrails and guardrails.enabled),
            "sources": [{"expert": s["expert"], "title": s["title"], "source": s["source"],
                         "superseded": s["superseded"], "chunk_id": s["id"]} for s in result["sources"]],
        },
    })


def _without_sources(message: dict) -> dict:
    """An assistant message without the ``[Sources]`` list this proxy appended to it."""
    content = message.get("content")
    if message.get("role") == "assistant" and isinstance(content, str):
        return {**message, "content": strip_sources(content)}
    return message


def _valid_messages(messages) -> bool:
    return isinstance(messages, list) and all(
        isinstance(m, dict) and isinstance(m.get("content"), (str, list, type(None)))
        # every part must be an object, or its text would skip redaction
        and (not isinstance(m.get("content"), list) or all(isinstance(p, dict) for p in m["content"]))
        for m in messages
    )


def _is_text_part(part) -> bool:
    return isinstance(part, dict) and isinstance(part.get("text"), str)


def _text_of(content) -> str:
    """The plain text of a message's content (a string or OpenAI content parts)."""
    if isinstance(content, list):
        return " ".join(p["text"] for p in content if _is_text_part(p))
    return content or ""


def _redact(message: dict) -> dict:
    """A copy of *message* with personal data removed from its text."""
    content = message.get("content")
    if isinstance(content, str):
        return {**message, "content": redact(content)[0]}
    if isinstance(content, list):
        return {**message, "content": [
            {**p, "text": redact(p["text"])[0]} if _is_text_part(p) else p for p in content
        ]}
    return message


def _bad_request(message: str) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": {"message": message, "type": "invalid_request_error"}},
    )


def _retrieval_error_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"error": {
            "message": "Document search is unavailable (embedding server or vector database), "
                       "so no answer was generated. Check /health.",
            "type": "server_error",
            "code": "retrieval_unavailable",
        }},
    )


def _llm_error_response():
    """Return a 502 error when the LLM is unreachable."""
    return JSONResponse(
        status_code=502,
        content={
            "error": {
                "message": "LLM backend unreachable or returned an error (is scripts/models.sh start running?)",
                "type": "server_error",
                "code": "llm_unavailable",
            }
        },
    )


def _blocked_response(reason: str):
    """Return a 403 response when guardrails block the request."""
    return JSONResponse(
        status_code=403,
        content={
            "error": {
                "message": reason,
                "type": "guardrails_blocked",
            }
        },
    )


def _log_proxy_request(messages: list[dict], stream: bool, bypass: bool) -> None:
    """Log proxy requests for audit."""
    msg_count = len(messages)
    roles = [m.get("role", "?") for m in messages]
    logger.info(
        "Proxy request: %d messages (%s), stream=%s, bypass=%s",
        msg_count,
        ", ".join(roles),
        stream,
        bypass,
    )
