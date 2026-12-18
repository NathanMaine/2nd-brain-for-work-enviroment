#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# Work Brain Trust preflight
# Usage: bash check_env.sh
#
# AI_BACKEND=remote (your organization's API, read from the environment or .env):
#   checks Docker, ports, the knowledge folder and that each model URL answers
#   with your API key. No hardware or model-file checks.
# AI_BACKEND=local (default): also checks Apple Silicon, memory, llama.cpp and model files.
# ─────────────────────────────────────────────────────────────
set -uo pipefail

NF_HOME="${NF_HOME:-$HOME/.neuralforge}"
PASS=0; WARN=0; FAIL=0
pass() { echo "  [PASS] $1"; PASS=$((PASS + 1)); }
warn() { echo "  [WARN] $1"; WARN=$((WARN + 1)); }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL + 1)); }

# Value of NAME from the environment, else the last NAME=... line in .env, else $2.
# Parsed the way Docker Compose reads .env: a quoted value keeps everything inside the
# quotes; an unquoted value ends at whitespace followed by "#" (inline comment).
getv() {
  local name="$1" default="${2:-}" val="${!1:-}" raw re_dq re_sq
  re_dq='^"([^"]*)"'; re_sq="^'([^']*)'"
  if [[ -z "$val" && -f .env ]] && grep -q "^${name}=" .env; then
    raw=$(grep "^${name}=" .env | tail -1 | cut -d= -f2-)
    raw="${raw#"${raw%%[![:space:]]*}"}"
    if [[ "$raw" =~ $re_dq ]]; then val="${BASH_REMATCH[1]}"
    elif [[ "$raw" =~ $re_sq ]]; then val="${BASH_REMATCH[1]}"
    else val=$(printf '%s' "$raw" | sed -E 's/[[:space:]]+#.*$//; s/[[:space:]]+$//'); fi
  fi
  echo "${val:-$default}"
}

BACKEND=$(getv AI_BACKEND local | tr '[:upper:]' '[:lower:]' | tr -d ' ')
case "$BACKEND" in local|remote) ;; *) echo "AI_BACKEND must be 'local' or 'remote', got '$BACKEND'"; exit 1;; esac

echo "Work Brain Trust preflight (AI_BACKEND=$BACKEND)"

if [[ "$BACKEND" == "local" ]]; then
  echo "Hardware"
  [[ "$(uname -s)" == "Darwin" ]] && pass "macOS" || fail "not macOS ($(uname -s))"
  [[ "$(uname -m)" == "arm64" ]] && pass "Apple Silicon (arm64)" || fail "not arm64 ($(uname -m)); Metal inference needs Apple Silicon"
  MEM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
  if [[ $MEM_GB -ge 48 ]]; then pass "RAM ${MEM_GB} GB"
  else fail "RAM ${MEM_GB} GB: 48 GB required (the 22 GB LLM exceeds the default macOS GPU memory limit on smaller Macs)"; fi
  FREE_GB=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  [[ ${FREE_GB:-0} -ge 35 ]] && pass "free disk ${FREE_GB} GB" || warn "free disk ${FREE_GB} GB (models need ~27 GB)"
fi

echo "Tools"
if [[ "$BACKEND" == "local" ]]; then
  command -v llama-server >/dev/null && pass "llama-server ($(llama-server --version 2>&1 | grep -m1 version))" \
    || fail "llama-server missing: brew install llama.cpp"
  command -v hf >/dev/null && pass "hf CLI" || warn "hf CLI missing (only needed for download): pip install -U 'huggingface_hub[cli]'"
fi
command -v curl >/dev/null && pass "curl" || fail "curl missing"
command -v python3 >/dev/null && pass "python3 ($(python3 --version 2>&1))" || warn "python3 missing (needed for scripts/smoke_test.py and examples/kb.py)"
if command -v docker >/dev/null; then
  pass "docker CLI"
  docker info >/dev/null 2>&1 && pass "Docker daemon running" || fail "Docker daemon not running: open Docker Desktop"
  docker compose version >/dev/null 2>&1 && pass "docker compose $(docker compose version --short 2>/dev/null)" || fail "docker compose v2 missing"
else
  fail "docker missing: install Docker Desktop (paid licence may be required at companies >250 staff) or Colima"
fi

if [[ "$BACKEND" == "remote" ]]; then
  echo "Model endpoints (your organization's API)"
  KEY=$(getv AI_API_KEY)
  AUTH_HEADER=$(getv AI_AUTH_HEADER Authorization)
  HEALTH_PATH=$(getv AI_HEALTH_PATH /v1/models)
  [[ -n "$KEY" ]] && pass "AI_API_KEY is set" || warn "AI_API_KEY is empty (fine only if the endpoint needs no key)"
  [[ -n "$(getv EMBED_DIM)" ]] || warn "EMBED_DIM not set: the default (2560) belongs to a local Qwen model; set the vector size of your embedding model"
  [[ -n "$(getv EMBED_MODEL)" ]] || warn "EMBED_MODEL not set: set the embedding model name your API expects"
  [[ -n "$(getv LLM_MODEL)" ]] || warn "LLM_MODEL not set: set the chat model name your API expects"

  # Prints the auth header line (nothing if no key). Piped to curl on stdin so the key
  # never appears in the process list.
  auth_line() {
    [[ -n "$KEY" ]] || return 0
    if [[ "$(printf '%s' "$AUTH_HEADER" | tr '[:upper:]' '[:lower:]')" == "authorization" ]]; then
      printf 'Authorization: Bearer %s\n' "$KEY"
    else
      printf '%s: %s\n' "$AUTH_HEADER" "$KEY"
    fi
  }

  check_endpoint() {  # label, url
    local label="$1" url="$2" code
    if [[ -z "$url" ]]; then fail "$label: URL not set (add it to .env)"; return; fi
    code=$(auth_line | curl -s -o /dev/null -m 10 -w '%{http_code}' -H @- "${url%/}${HEALTH_PATH}" 2>/dev/null)
    case "$code" in
      200) pass "$label: ${url%/}${HEALTH_PATH} answered 200" ;;
      401|403) fail "$label: HTTP $code: the API rejected the key (check AI_API_KEY / AI_AUTH_HEADER)" ;;
      404) fail "$label: HTTP 404 on ${HEALTH_PATH}: set AI_HEALTH_PATH to a path your API serves, or check the URL (give the base URL, without /v1)" ;;
      000|"") fail "$label: no response from ${url} (network, VPN or URL)" ;;
      *) fail "$label: HTTP $code from ${url%/}${HEALTH_PATH}" ;;
    esac
  }
  check_endpoint "chat (LLM_URL)" "$(getv LLM_URL)"
  check_endpoint "embeddings (EMBED_URL)" "$(getv EMBED_URL)"

  # A real embeddings call (one short input): the vector size must equal EMBED_DIM, because
  # the Qdrant collection is created with that size. A mismatch otherwise only shows up as
  # failed indexing later, and every sync sends the failing files for embedding again.
  check_embedding_size() {
    local url="$1" model dim body got
    [[ -n "$url" ]] || return 0
    model=$(getv EMBED_MODEL qwen3-embedding-4b); dim=$(getv EMBED_DIM 2560)
    body=$(auth_line | curl -s -m 30 -H @- -H 'Content-Type: application/json' \
      -d "{\"model\": \"${model}\", \"input\": [\"dimension check\"]}" "${url%/}/v1/embeddings" 2>/dev/null)
    got=$(printf '%s' "$body" | python3 -c 'import json,sys
try: print(len(json.load(sys.stdin)["data"][0]["embedding"]))
except Exception: print("")' 2>/dev/null)
    if [[ -z "$got" ]]; then
      fail "embedding size: POST ${url%/}/v1/embeddings did not return a vector (check EMBED_MODEL='${model}' and the key)"
    elif [[ "$got" == "$dim" ]]; then
      pass "embedding size: model returns $got dimensions, matches EMBED_DIM"
    else
      fail "embedding size: model returns $got dimensions but EMBED_DIM=$dim. Set EMBED_DIM=$got and use a new QDRANT_COLLECTION"
    fi
  }
  check_embedding_size "$(getv EMBED_URL)"
  RERANK_ON=$(getv RERANK_ENABLED true | tr '[:upper:]' '[:lower:]')
  case "$RERANK_ON" in
    1|true|yes|on) check_endpoint "rerank (RERANK_URL)" "$(getv RERANK_URL)" ;;
    *) pass "reranking disabled (RERANK_ENABLED=false)" ;;
  esac
else
  echo "Models ($NF_HOME/models)"
  for f in Qwen3.6-35B-A3B-UD-Q4_K_M.gguf qwen3-reranker-0.6b-q8_0.gguf; do
    [[ -f "$NF_HOME/models/$f" ]] && pass "$f" || warn "$f not downloaded (scripts/models.sh download)"
  done
  if [[ -f "$NF_HOME/models/Qwen3-Embedding-4B-Q8_0.gguf" || -f "$NF_HOME/models/Qwen3-Embedding-0.6B-Q8_0.gguf" ]]; then
    pass "Qwen3-Embedding GGUF"
  else
    warn "Qwen3-Embedding GGUF not downloaded (scripts/models.sh download)"
  fi
fi

echo "Ports"
if [[ "$BACKEND" == "local" ]]; then PORTS="8080 8081 8082 8090"; else PORTS="8090"; fi
for p in $PORTS; do
  if lsof -nP -iTCP:$p -sTCP:LISTEN >/dev/null 2>&1; then
    warn "port $p in use by $(lsof -nP -iTCP:$p -sTCP:LISTEN | awk 'NR==2 {print $1}') (fine if it is Work Brain Trust)"
  else
    pass "port $p free"
  fi
done

echo "Knowledge folder"
KDIR=$(getv KNOWLEDGE_HOST_DIR "$HOME/Knowledge")
KDIR="${KDIR/#\~/$HOME}"
if [[ -d "$KDIR" ]]; then
  N=$(find "$KDIR" -type f \( -name '*.md' -o -name '*.txt' -o -name '*.pdf' -o -name '*.docx' -o -name '*.pptx' -o -name '*.xlsx' -o -name '*.html' -o -name '*.csv' \) 2>/dev/null | wc -l | tr -d ' ')
  EMPTY=$(find "$KDIR" -type f -size 0 2>/dev/null | wc -l | tr -d ' ')
  pass "$KDIR ($N supported files)"
  [[ $EMPTY -gt 0 ]] && warn "$EMPTY zero-byte files: OneDrive online-only placeholders are skipped; set the folder to 'Always keep on this device'"
else
  warn "$KDIR not found: create it or set KNOWLEDGE_HOST_DIR in .env"
fi

echo
echo "  $PASS passed, $WARN warnings, $FAIL failed"
[[ $FAIL -eq 0 ]]
