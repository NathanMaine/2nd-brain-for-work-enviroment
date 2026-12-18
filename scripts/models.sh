#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# Work Brain Trust local model servers (native macOS, Metal GPU)
# Only needed for local mode. With AI_BACKEND=remote (your organization's API) skip this script.
#
#   scripts/models.sh download   fetch the three GGUF files (~27 GB)
#   scripts/models.sh start      start llama-server x3 in the background
#   scripts/models.sh stop       stop them
#   scripts/models.sh status     health of each server
#   scripts/models.sh logs NAME  tail a server log (llm | embed | rerank)
#
# Env overrides:
#   NF_HOME          state dir (default ~/.neuralforge): models/, run/, logs/
#   EMBED_PROFILE    "full" (Qwen3-Embedding-4B, 2560-dim, default) or
#                    "lite" (Qwen3-Embedding-0.6B, 1024-dim). If you pick lite,
#                    set EMBED_DIM=1024 and EMBED_MODEL=qwen3-embedding-0.6b in .env
#   LLAMA_HOST       bind address (default 127.0.0.1 = not reachable from the network)
#   LLM_CTX          LLM context size across all slots (default 32768)
#   LLM_PARALLEL     LLM parallel slots (default 2)
# ─────────────────────────────────────────────────────────────
set -euo pipefail

NF_HOME="${NF_HOME:-$HOME/.neuralforge}"
MODEL_DIR="$NF_HOME/models"
RUN_DIR="$NF_HOME/run"
LOG_DIR="$NF_HOME/logs"
LLAMA_HOST="${LLAMA_HOST:-127.0.0.1}"
LLM_CTX="${LLM_CTX:-32768}"
LLM_PARALLEL="${LLM_PARALLEL:-2}"
EMBED_PROFILE="${EMBED_PROFILE:-full}"

# name | port | HF repo | file | alias
LLM_REPO="unsloth/Qwen3.6-35B-A3B-GGUF"
LLM_FILE="Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
LLM_ALIAS="qwen3.6-35b-a3b"
LLM_PORT=8080

if [[ "$EMBED_PROFILE" == "lite" ]]; then
  EMBED_REPO="Qwen/Qwen3-Embedding-0.6B-GGUF"
  EMBED_FILE="Qwen3-Embedding-0.6B-Q8_0.gguf"
  EMBED_ALIAS="qwen3-embedding-0.6b"
else
  EMBED_REPO="Qwen/Qwen3-Embedding-4B-GGUF"
  EMBED_FILE="Qwen3-Embedding-4B-Q8_0.gguf"
  EMBED_ALIAS="qwen3-embedding-4b"
fi
EMBED_PORT=8081

RERANK_REPO="ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF"
RERANK_FILE="qwen3-reranker-0.6b-q8_0.gguf"
RERANK_ALIAS="qwen3-reranker-0.6b"
RERANK_PORT=8082

die() { echo "error: $*" >&2; exit 1; }

need() {
  command -v "$1" >/dev/null 2>&1 || die "$1 not found. $2"
}

port_of() {
  case "$1" in
    llm) echo "$LLM_PORT" ;;
    embed) echo "$EMBED_PORT" ;;
    rerank) echo "$RERANK_PORT" ;;
    *) die "unknown server '$1' (llm | embed | rerank)" ;;
  esac
}

download() {
  need hf "Install the Hugging Face CLI: pip install -U 'huggingface_hub[cli]'  (or: brew install huggingface-cli)"
  mkdir -p "$MODEL_DIR"
  local avail_gb
  avail_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  if [[ "${avail_gb:-0}" -lt 35 ]]; then
    die "only ${avail_gb} GB free under \$HOME; ~27 GB of models plus headroom is needed"
  fi
  hf download "$RERANK_REPO" "$RERANK_FILE" --local-dir "$MODEL_DIR"
  hf download "$EMBED_REPO" "$EMBED_FILE" --local-dir "$MODEL_DIR"
  hf download "$LLM_REPO" "$LLM_FILE" --local-dir "$MODEL_DIR"
  echo "models in $MODEL_DIR:"
  ls -lh "$MODEL_DIR"/*.gguf
}

running() {
  local pidfile="$RUN_DIR/$1.pid"
  [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null
}

launch() {
  local name="$1"; shift
  if running "$name"; then
    echo "$name already running (pid $(cat "$RUN_DIR/$name.pid"))"
    return
  fi
  nohup llama-server "$@" >"$LOG_DIR/$name.log" 2>&1 &
  echo $! >"$RUN_DIR/$name.pid"
  echo "started $name (pid $!), log: $LOG_DIR/$name.log"
}

wait_healthy() {
  local name="$1" port="$2" tries=0
  until curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    tries=$((tries + 1))
    if ! running "$name"; then
      echo "  $name exited; last log lines:"; tail -n 20 "$LOG_DIR/$name.log"; return 1
    fi
    [[ $tries -ge 180 ]] && { echo "  $name not healthy after 180 s"; return 1; }
    sleep 1
  done
  echo "  $name healthy on :$port"
}

start() {
  need llama-server "Install llama.cpp: brew install llama.cpp"
  mkdir -p "$RUN_DIR" "$LOG_DIR"
  for f in "$LLM_FILE" "$EMBED_FILE" "$RERANK_FILE"; do
    [[ -f "$MODEL_DIR/$f" ]] || die "missing $MODEL_DIR/$f (run: scripts/models.sh download)"
  done

  launch embed -m "$MODEL_DIR/$EMBED_FILE" --alias "$EMBED_ALIAS" \
    --host "$LLAMA_HOST" --port "$EMBED_PORT" \
    --embedding --pooling last -c 8192 -b 8192 -ub 8192 -np 4 -ngl 999

  launch rerank -m "$MODEL_DIR/$RERANK_FILE" --alias "$RERANK_ALIAS" \
    --host "$LLAMA_HOST" --port "$RERANK_PORT" \
    --rerank -c 8192 -b 8192 -ub 8192 -np 4 -ngl 999

  launch llm -m "$MODEL_DIR/$LLM_FILE" --alias "$LLM_ALIAS" \
    --host "$LLAMA_HOST" --port "$LLM_PORT" \
    -c "$LLM_CTX" -np "$LLM_PARALLEL" -ngl 999 -fa on --jinja

  echo "waiting for servers (the LLM can take a minute to load)..."
  local ok=0
  wait_healthy embed "$EMBED_PORT" || ok=1
  wait_healthy rerank "$RERANK_PORT" || ok=1
  wait_healthy llm "$LLM_PORT" || ok=1
  return $ok
}

stop() {
  for name in llm embed rerank; do
    if running "$name"; then
      kill "$(cat "$RUN_DIR/$name.pid")" && echo "stopped $name"
    fi
    rm -f "$RUN_DIR/$name.pid"
  done
}

status() {
  local rc=0
  for name in llm embed rerank; do
    local port; port=$(port_of "$name")
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      echo "$name  :$port  healthy"
    elif running "$name"; then
      echo "$name  :$port  starting (pid $(cat "$RUN_DIR/$name.pid"))"; rc=1
    else
      echo "$name  :$port  down"; rc=1
    fi
  done
  return $rc
}

case "${1:-}" in
  download) download ;;
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  logs) tail -n 100 -f "$LOG_DIR/${2:?name: llm | embed | rerank}.log" ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
