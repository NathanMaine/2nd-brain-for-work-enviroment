# ─────────────────────────────────────────────────────────────
# Work Brain Trust API
# Runs natively on linux/arm64 under Docker Desktop for Mac.
# Models are NOT in this image. They are called over HTTP: on your organization's
# AI API (AI_BACKEND=remote, the primary setup) or, optionally, on llama.cpp servers
# on the Mac host (scripts/models.sh) because containers cannot use the Metal GPU.
# ─────────────────────────────────────────────────────────────
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY forge ./forge
COPY web ./web

RUN mkdir -p data/logs data/graph data/notes \
    && useradd --create-home --uid 1000 forge \
    && chown -R forge:forge /app
USER forge

EXPOSE 8090

# Liveness only: "/" makes no outbound calls. /health pings every model endpoint with the
# API key, so polling it every 30 s would cost calls and time out on a slow remote API.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8090/', timeout=4).status_code == 200 else 1)"

# One worker: the graph engine, scheduler and knowledge-folder sync are
# in-process singletons. Several workers would each run their own
# scheduler and overwrite each other's graph files.
CMD ["uvicorn", "forge.api.main:app", "--host", "0.0.0.0", "--port", "8090", "--workers", "1"]
