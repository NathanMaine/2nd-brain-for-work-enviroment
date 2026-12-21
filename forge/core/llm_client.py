"""LLM client for any OpenAI-compatible chat endpoint.

Works against an organization's hosted API (``AI_BACKEND=remote``, API key
sent on every request) or a local llama.cpp ``llama-server``.  Reasoning
models such as Qwen3.6 may emit ``<think>...</think>`` blocks, which are
stripped from the content before callers see it.  The llama.cpp-only
``chat_template_kwargs.enable_thinking`` field is sent only when
``LLM_SEND_TEMPLATE_KWARGS`` is true (the local default).
"""

import json
import logging
import re

import httpx

import forge.config as config
from forge.core.utils import ai_headers

log = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _timeout() -> httpx.Timeout:
    return httpx.Timeout(config.LLM_TIMEOUT, connect=10.0)


def _payload(messages: list[dict], max_tokens: int, temperature: float, stream: bool) -> dict:
    payload = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if config.LLM_SEND_TEMPLATE_KWARGS:
        payload["chat_template_kwargs"] = {"enable_thinking": config.LLM_ENABLE_THINKING}
    return payload


def strip_thinking(text: str) -> str:
    """Remove ``<think>`` blocks (including an unterminated leading one)."""
    if not text:
        return text
    text = _THINK_RE.sub("", text)
    if text.lstrip().startswith("<think>"):
        # Unterminated reasoning block: nothing usable follows it
        return ""
    return text.strip()


async def chat_completion(
    messages: list[dict],
    max_tokens: int = 1000,
    temperature: float = 0.7,
    stream: bool = False,
    response_format: dict | None = None,
) -> dict | None:
    """POST to ``/v1/chat/completions``.

    Returns the full response dict (with thinking stripped from the message
    content) on success, or None on error.
    """
    url = f"{config.LLM_URL}/v1/chat/completions"
    payload = _payload(messages, max_tokens, temperature, stream)
    if response_format is not None:
        payload["response_format"] = response_format
    try:
        async with httpx.AsyncClient(timeout=_timeout(), headers=ai_headers()) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                log.warning("LLM returned empty response body")
                return None
            try:
                msg = data["choices"][0]["message"]
                if isinstance(msg.get("content"), str):
                    msg["content"] = strip_thinking(msg["content"])
            except (KeyError, IndexError, TypeError):
                pass
            return data
    except httpx.TimeoutException:
        log.error("LLM request timed out: %s", url)
        return None
    except httpx.HTTPStatusError as exc:
        log.error("LLM HTTP %s: %s", exc.response.status_code, exc.response.text[:300])
        return None
    except httpx.ConnectError:
        log.error("LLM connection refused: %s (check LLM_URL%s)", url,
                  "" if config.AI_BACKEND == "remote" else "; is scripts/models.sh start running?")
        return None
    except Exception:
        log.exception("Unexpected LLM error")
        return None


def _extract_json(text: str) -> dict | None:
    """Parse JSON from plain text, markdown-fenced blocks, or embedded braces."""
    stripped = strip_thinking(text or "").strip()
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", stripped, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1).strip())
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

    return None


async def classify_json(
    prompt: str,
    max_retries: int = 2,
    max_tokens: int = 800,
    system: str | None = None,
) -> dict | None:
    """Send *prompt* and parse a JSON object from the reply.

    Requests the OpenAI ``json_object`` response format and retries on malformed
    output up to *max_retries* times.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(1, max_retries + 1):
        result = await chat_completion(
            messages,
            max_tokens=max_tokens,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        if result is None:
            return None

        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            log.warning("Malformed LLM response structure (attempt %d/%d)", attempt, max_retries)
            continue

        parsed = _extract_json(content)
        if parsed is not None:
            return parsed

        log.warning(
            "Failed to parse JSON from LLM response (attempt %d/%d): %.120s",
            attempt, max_retries, content,
        )

    log.error("All %d JSON-parse retries exhausted", max_retries)
    return None


class LLMStreamError(RuntimeError):
    """A streaming completion failed (so an empty answer is never passed off as one)."""


async def stream_completion(
    messages: list[dict],
    max_tokens: int = 1000,
    temperature: float = 0.7,
):
    """Async generator yielding parsed SSE chunks from a streaming completion.

    The final ``data: [DONE]`` sentinel is not yielded. Raises
    :class:`LLMStreamError` if the request fails or yields nothing.
    """
    url = f"{config.LLM_URL}/v1/chat/completions"
    received = False
    payload = _payload(messages, max_tokens, temperature, True)
    try:
        async with httpx.AsyncClient(timeout=_timeout(), headers=ai_headers()) as client:
            async with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[len("data: "):]
                    if data_str == "[DONE]":
                        received = True
                        break
                    try:
                        chunk = json.loads(data_str)
                        received = True
                        yield chunk
                    except json.JSONDecodeError:
                        log.warning("Unparseable SSE chunk: %.120s", data_str)
    except httpx.TimeoutException as exc:
        log.error("LLM stream timed out: %s", url)
        raise LLMStreamError("timed out") from exc
    except httpx.HTTPStatusError as exc:
        log.error("LLM stream HTTP %s", exc.response.status_code)
        raise LLMStreamError(f"HTTP {exc.response.status_code}") from exc
    except httpx.ConnectError as exc:
        log.error("LLM stream connection refused: %s", url)
        raise LLMStreamError("connection refused") from exc
    except Exception as exc:
        log.exception("Unexpected LLM stream error")
        raise LLMStreamError(type(exc).__name__) from exc
    if not received:
        log.error("LLM stream ended without any data: %s", url)
        raise LLMStreamError("empty stream")


async def ping(url: str | None = None) -> bool:
    """Return True if *url* (default LLM_URL) answers ``AI_HEALTH_PATH`` with 200.

    The API key is sent, so a rejected key (401/403) reads as unhealthy.
    """
    target = (url or config.LLM_URL).rstrip("/") + config.AI_HEALTH_PATH
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.0), headers=ai_headers()) as client:
            resp = await client.get(target)
            return resp.status_code == 200
    except (httpx.HTTPError, httpx.InvalidURL):
        return False
