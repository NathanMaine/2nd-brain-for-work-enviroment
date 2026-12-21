"""NeuralForge FastAPI application with lifespan management.

Initializes the Qdrant collection, graph store and engine, bootstraps the
graph, and starts the background scheduler on startup.  Cleans up on
shutdown.
"""
import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager

from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

import forge.config as config
from fastapi.staticfiles import StaticFiles

from forge.api.middleware.audit import AuditMiddleware
from forge.api.routes import analysis, dashboard, events, graph, ingest, proxy, search
from forge.graph.store import GraphStore
from forge.graph.engine import GraphEngine
from forge.graph.bootstrap import bootstrap_graph
from forge.guardrails.rails import GuardrailsEngine
from forge.workers.scheduler import start_scheduler, stop_scheduler
from forge.mcp.transport import router as mcp_router

logger = logging.getLogger(__name__)

# Module-level singletons set during lifespan
graph_store: GraphStore | None = None
graph_engine: GraphEngine | None = None
guardrails_engine: GuardrailsEngine | None = None
collection_status: str = "unknown"


def get_graph_engine() -> GraphEngine | None:
    """Return the global GraphEngine (set during lifespan)."""
    return graph_engine


def get_graph_store() -> GraphStore | None:
    """Return the global GraphStore (set during lifespan)."""
    return graph_store


def get_guardrails_engine() -> GuardrailsEngine | None:
    """Return the global GuardrailsEngine (set during lifespan)."""
    return guardrails_engine


async def _ensure_collection_with_retry(qdrant_client, attempts: int | None = None, delay: float = 2.0) -> str:
    import asyncio

    attempts = attempts if attempts is not None else int(os.environ.get("QDRANT_STARTUP_ATTEMPTS", "15"))
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            return qdrant_client.ensure_collection(config.EMBED_DIM)
        except qdrant_client.CollectionDimensionMismatch as exc:
            logger.error("%s", exc)
            return "dimension_mismatch"
        except Exception as exc:  # noqa: BLE001 - Qdrant may simply not be up yet; any failure is retried
            if attempt >= attempts:
                logger.warning("Qdrant unavailable after %d attempts (non-fatal): %s", attempts, exc)
                return "unavailable"
            await asyncio.sleep(delay)
    return "unavailable"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle for the NeuralForge application."""
    global graph_store, graph_engine, guardrails_engine, collection_status

    # --- Startup ---
    logger.info("NeuralForge starting up...")
    config.warn_retired_settings()

    # 0. Ensure the Qdrant collection exists with the embedding dimension.
    #    Qdrant may still be starting (compose only orders start-up), so retry.
    from forge.core import qdrant_client
    collection_status = await _ensure_collection_with_retry(qdrant_client)

    # 1. Init graph store + engine
    graph_store = GraphStore()
    graph_engine = GraphEngine(graph_store)
    graph_engine.load()
    logger.info("Graph engine loaded: %d nodes, %d edges",
                graph_engine.node_count(), graph_engine.edge_count())

    # 2. Bootstrap graph (only runs if empty)
    try:
        bootstrap_result = bootstrap_graph(graph_engine)
        if not bootstrap_result.get("skipped"):
            graph_store.save()
            logger.info("Graph bootstrapped: %s", bootstrap_result)
    except Exception:
        logger.warning("Bootstrap failed (non-fatal)", exc_info=True)

    # 3. Init guardrails
    guardrails_engine = GuardrailsEngine(graph_engine=graph_engine)

    # 4. Start background scheduler
    try:
        start_scheduler()
    except Exception:
        logger.warning("Scheduler start failed (non-fatal)", exc_info=True)

    logger.info("NeuralForge ready")
    yield

    # --- Shutdown ---
    logger.info("NeuralForge shutting down...")
    stop_scheduler()
    if graph_store is not None:
        graph_store.save()
    logger.info("NeuralForge stopped")


app = FastAPI(
    title="NeuralForge",
    version="1.0.0",
    description="Knowledge graph with layered RAG, using an organization's hosted AI API or local llama.cpp models",
    lifespan=lifespan,
)

# --- Middleware ---
app.add_middleware(AuditMiddleware)

_PROTECTED_PREFIXES = ("/api/", "/v1/", "/mcp")


@app.middleware("http")
async def require_api_token(request: Request, call_next):
    """If FORGE_API_TOKEN is set, require it on /api, /v1 and /mcp.

    Accepted as ``Authorization: Bearer <token>``.  The SSE stream
    (``GET /api/events``) also accepts ``?token=`` because browsers cannot
    set headers on EventSource.  ``/health`` and the dashboard page stay open.
    """
    token = config.FORGE_API_TOKEN
    path = request.scope["path"]  # not request.url, which is rebuilt from the Host header
    if token and path.startswith(_PROTECTED_PREFIXES):
        supplied = request.headers.get("authorization", "")
        ok = hmac.compare_digest(supplied, f"Bearer {token}")
        if not ok and path == "/api/events":
            ok = hmac.compare_digest(request.query_params.get("token", ""), token)
        if not ok:
            return JSONResponse(status_code=401, content={"error": "unauthorized"})
    return await call_next(request)


_SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


def _hostname(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _refuse(what: str, value: str) -> JSONResponse:
    logger.warning("Refused request with %s %r", what, value[:200])
    return JSONResponse(status_code=403, content={"error": (
        f"{what} not allowed. Use http://localhost:8090, or add the host name to FORGE_ALLOWED_HOSTS.")})


@app.middleware("http")
async def require_local_host(request: Request, call_next):
    """Refuse requests a web page could aim at this loopback service.

    A foreign ``Host`` means DNS rebinding. A write must come from the page this
    server served (another local web app is a different origin), or from a host
    the user listed, for a reverse proxy. ``Sec-Fetch-Site`` catches cross-origin
    reads that carry no Origin. Clients outside a browser send neither.
    """
    host = request.headers.get("host", "")
    if _hostname(f"//{host}") not in config.ALLOWED_HOSTS:
        return _refuse("Host", host)
    origin = request.headers.get("origin")
    if origin is not None and request.method not in _SAFE_METHODS \
            and origin.partition("://")[2].lower() != host.lower() \
            and _hostname(origin) not in config.EXTRA_HOSTS:
        return _refuse("Origin", origin)
    site = request.headers.get("sec-fetch-site", "")
    if site in ("cross-site", "same-site") and request.scope["path"].startswith(_PROTECTED_PREFIXES):
        return _refuse("Cross-origin request from site", site)
    return await call_next(request)


# --- Static files ---
_web_dir = os.path.join(os.path.dirname(__file__), "..", "..", "web")
if os.path.isdir(_web_dir):
    app.mount("/static", StaticFiles(directory=_web_dir), name="static")

# --- Routers ---
app.include_router(analysis.router)
app.include_router(dashboard.router)
app.include_router(search.router)
app.include_router(events.router)
app.include_router(graph.router)
app.include_router(ingest.router)
app.include_router(proxy.router)
app.include_router(mcp_router)


# --- Root routes ---

@app.get("/", include_in_schema=False)
async def serve_index():
    """Serve the dashboard index.html."""
    index_path = os.path.join(_web_dir, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "NeuralForge API is running. No web UI found."})


@app.get("/health")
async def health_check():
    """Health with a real check of every dependency.

    ``status`` is ``healthy`` only if Qdrant and all three model servers
    respond; otherwise ``degraded`` with the failing parts listed.
    """
    from forge.core import llm_client, qdrant_client
    from forge.workers.scheduler import is_running as scheduler_running

    try:
        qdrant_status = qdrant_client.get_status()
    except Exception:  # a health probe must report "red", not fail
        logger.warning("Qdrant status check failed", exc_info=True)
        qdrant_status = "red"

    async def _skipped():
        return None

    # Concurrent: each ping can take up to 3 s, and the three are independent.
    llm_ok, embed_ok, rerank_ok = await asyncio.gather(
        llm_client.ping(config.LLM_URL),
        llm_client.ping(config.EMBED_URL),
        llm_client.ping(config.RERANK_URL) if config.RERANK_ENABLED else _skipped(),
    )
    models = {"llm": llm_ok, "embedding": embed_ok, "reranker": rerank_ok}

    engine = get_graph_engine()
    graph_nodes = engine.node_count() if engine else 0
    graph_edges = engine.edge_count() if engine else 0

    problems = []
    if qdrant_status == "red":
        problems.append("qdrant")
    if collection_status == "dimension_mismatch":
        problems.append("qdrant_collection_dimension")
    problems += [name for name, ok in models.items() if ok is False]

    return {
        "status": "healthy" if not problems else "degraded",
        "problems": problems,
        "version": "1.1.0-apple-silicon",
        "services": {
            "qdrant": qdrant_status,
            "collection": collection_status,
            "models": models,
            "graph": {
                "nodes": graph_nodes,
                "edges": graph_edges,
            },
            "guardrails": {
                "enabled": guardrails_engine.enabled if guardrails_engine else False,
                "judge": config.GUARDRAILS_JUDGE,
            },
            "scheduler": {
                "running": scheduler_running(),
            },
        },
    }
