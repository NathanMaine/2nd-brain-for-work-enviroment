"""MCP transport -- FastAPI router for JSON-RPC 2.0 over HTTP.

Supports both single and batch JSON-RPC requests at POST /mcp (MCP
"Streamable HTTP" transport, JSON responses only).  Notifications are
processed and answered with ``202 Accepted`` and no body, as the transport
spec requires.
"""
import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from forge.mcp.server import (
    INVALID_REQUEST,
    PARSE_ERROR,
    _error_response,
    handle_request,
    is_notification,
)

router = APIRouter(tags=["mcp"])
logger = logging.getLogger(__name__)


@router.post("/mcp")
async def mcp_endpoint(request: Request):
    """JSON-RPC 2.0 endpoint for Model Context Protocol.

    Accepts single requests or batch arrays.
    """
    try:
        body = await request.json()
    except (ValueError, RecursionError):  # malformed JSON, bytes that are not UTF-8, or nesting past the recursion limit
        return JSONResponse(
            content=_error_response(None, PARSE_ERROR, "Invalid JSON"),
            status_code=200,  # JSON-RPC always returns 200
        )

    # Batch request
    if isinstance(body, list):
        if not body:
            return JSONResponse(
                content=_error_response(None, INVALID_REQUEST, "Empty batch"),
                status_code=200,
            )
        responses = []
        for item in body:
            result = await handle_request(item)
            if not is_notification(item):
                responses.append(result)
        if not responses:
            return Response(status_code=202)
        return JSONResponse(content=responses, status_code=200)

    # Single request
    if isinstance(body, dict):
        response = await handle_request(body)
        if is_notification(body):
            return Response(status_code=202)
        return JSONResponse(content=response, status_code=200)

    return JSONResponse(
        content=_error_response(None, INVALID_REQUEST, "Expected object or array"),
        status_code=200,
    )
