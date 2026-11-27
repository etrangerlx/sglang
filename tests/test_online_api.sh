#!/usr/bin/env bash
# Mini-SGLang OpenAI-compatible API smoke test.
#
# This script reproduces the standard deployment + curl verification flow:
#   1. python -m minisgl --model <MODEL_PATH> --host <HOST> --port <PORT>
#   2. curl http://127.0.0.1:1919/v1/models
#   3. curl http://127.0.0.1:1919/v1/chat/completions -d '{...}'
#
# It can either start the server itself (default) or reuse an already running
# server. Every request is validated, not just printed.
#
# Usage:
#   bash tests/test_online_api.sh
#   MODEL_PATH=/path/to/model PORT=30000 bash tests/test_online_api.sh
#   START_SERVER=never bash tests/test_online_api.sh   # server already running
#
# Environment variables:
#   MODEL_PATH     model directory or HF repo id   (default: /workspace/models/Qwen3-0.6B)
#   HOST / PORT    server address                  (default: 127.0.0.1 / 1919)
#   MAX_TOKENS     max_tokens in chat request      (default: 100)
#   START_SERVER   auto | always | never           (default: auto)
#   WAIT_TIMEOUT   seconds to wait for readiness   (default: 300)
#   REQ_TIMEOUT    per-request curl timeout (s)    (default: 120)
#   LOG_FILE       server log when started here    (default: /tmp/minisgl_api_test.log)

set -Eeuo pipefail

MODEL_PATH="${MODEL_PATH:-/workspace/models/Qwen3-0.6B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-1919}"
MAX_TOKENS="${MAX_TOKENS:-100}"
START_SERVER="${START_SERVER:-auto}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-300}"
REQ_TIMEOUT="${REQ_TIMEOUT:-120}"
LOG_FILE="${LOG_FILE:-/tmp/minisgl_api_test.log}"
BASE_URL="http://${HOST}:${PORT}"

SERVER_PID=""
SERVER_PGID=""

log()  { printf '[api-test] %s\n' "$*"; }
fail() { printf '[api-test] FAIL: %s\n' "$*" >&2; exit 1; }

usage() {
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    log "Stopping server (pid=$SERVER_PID)..."
    if [[ -n "$SERVER_PGID" ]]; then
      kill -TERM -- "-$SERVER_PGID" 2>/dev/null || true
    else
      kill -TERM "$SERVER_PID" 2>/dev/null || true
    fi
    for _ in {1..20}; do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 0.2
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      if [[ -n "$SERVER_PGID" ]]; then
        kill -KILL -- "-$SERVER_PGID" 2>/dev/null || true
      else
        kill -KILL "$SERVER_PID" 2>/dev/null || true
      fi
    fi
  fi
}
trap cleanup EXIT INT TERM

server_ready() {
  curl -fsS -m 3 "${BASE_URL}/v1/models" >/dev/null 2>&1
}

# ---------------------------------------------------------------------------
# 1. Start the server if needed
# ---------------------------------------------------------------------------
if server_ready; then
  if [[ "$START_SERVER" == "always" ]]; then
    fail "port ${PORT} is already serving; START_SERVER=always requires a free port"
  fi
  log "Reusing running server at ${BASE_URL}"
else
  [[ "$START_SERVER" != "never" ]] || fail "no server at ${BASE_URL} and START_SERVER=never"

  log "Starting: python -m minisgl --model ${MODEL_PATH} --host ${HOST} --port ${PORT}"
  log "Server log: ${LOG_FILE}"
  setsid python -m minisgl \
    --model "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    >"$LOG_FILE" 2>&1 &
  SERVER_PID=$!
  SERVER_PGID="$(ps -o pgid= -p "$SERVER_PID" 2>/dev/null | tr -d ' ' || true)"

  log "Waiting for server readiness (timeout ${WAIT_TIMEOUT}s)..."
  deadline=$((SECONDS + WAIT_TIMEOUT))
  until server_ready; do
    if (( SECONDS >= deadline )); then
      tail -40 "$LOG_FILE" >&2 || true
      fail "server did not become ready within ${WAIT_TIMEOUT}s; see ${LOG_FILE}"
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -40 "$LOG_FILE" >&2 || true
      fail "server process exited during startup; see ${LOG_FILE}"
    fi
    sleep 1
  done
  log "Server is ready."
fi

# ---------------------------------------------------------------------------
# 2. GET /v1/models
# ---------------------------------------------------------------------------
log "GET ${BASE_URL}/v1/models"
models_resp="$(curl -fsS -m "$REQ_TIMEOUT" "${BASE_URL}/v1/models")" \
  || fail "GET /v1/models failed"
printf '%s\n' "$models_resp"

printf '%s' "$models_resp" | python3 -c '
import json, sys
data = json.load(sys.stdin).get("data", [])
ids = [item.get("id") for item in data]
assert sys.argv[1] in ids, f"model id {sys.argv[1]!r} not in /v1/models: {ids}"
' "$MODEL_PATH" || fail "/v1/models does not advertise ${MODEL_PATH}"
log "PASS: /v1/models"

# ---------------------------------------------------------------------------
# 3. POST /v1/chat/completions (non-streaming)
# ---------------------------------------------------------------------------
log "POST ${BASE_URL}/v1/chat/completions"
chat_resp="$(curl -fsS -m "$REQ_TIMEOUT" \
  -H 'Content-Type: application/json' \
  -d @- "${BASE_URL}/v1/chat/completions" <<EOF
{
  "model": "${MODEL_PATH}",
  "messages": [{"role": "user", "content": "Hello! Briefly introduce yourself."}],
  "max_tokens": ${MAX_TOKENS}
}
EOF
)" || fail "POST /v1/chat/completions failed"
printf '%s\n' "$chat_resp"

content="$(printf '%s' "$chat_resp" | python3 -c '
import json, sys
resp = json.load(sys.stdin)
content = resp["choices"][0]["message"]["content"]
assert content and content.strip(), "empty assistant content"
print(content)
')" || fail "invalid /v1/chat/completions response"
log "PASS: /v1/chat/completions"
log "Assistant: ${content}"

log "All API smoke tests passed."
