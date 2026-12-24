#!/bin/sh
# Single-container start for Render: the gRPC AuthService (users and sessions)
# and ChatService (chats, the background workers) on loopback, each with its own
# SQLite file, plus the FastAPI app on $PORT. If any process exits, the
# container exits so Render restarts it.
set -eu

if ! [ -w "$(dirname "${DB_PATH:-/data/app.db}")" ]; then
  echo "Database directory for DB_PATH=${DB_PATH:-/data/app.db} is not writable." >&2
  exit 1
fi

# The services trust only this token. All processes share this container, so
# a random one is made when none is set; set it yourself to keep it fixed.
if [ -z "${INTERNAL_SERVICE_TOKEN:-}" ]; then
  INTERNAL_SERVICE_TOKEN=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
fi
export INTERNAL_SERVICE_TOKEN

# glibc keeps up to 8 memory pools per CPU core in each process, and they stay
# large after a busy moment: too much for five processes on a 512 MB host.
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

GRPC_BIND=127.0.0.1 python -m backend.chat.main &
SERVICE_PID=$!

# Chat first: it restores its database (from S3 on Render) before it listens.
python - <<'PY'
import grpc
grpc.channel_ready_future(grpc.insecure_channel("127.0.0.1:50051")).result(timeout=60)
PY

# Then auth, which on its first start copies the users from chat's file.
AUTH_BIND=127.0.0.1:50053 AUTH_DB_PATH="${AUTH_DB_PATH:-/data/auth.db}" \
  AUTH_IMPORT_FROM="${DB_PATH:-/data/app.db}" python -m backend.auth.main &
AUTH_PID=$!

# Records copies chat's journal and tracker records once, from chat's file.
RECORDS_BIND=127.0.0.1:50052 RECORDS_DB_PATH="${RECORDS_DB_PATH:-/data/records.db}" \
  RECORDS_IMPORT_FROM="${DB_PATH:-/data/app.db}" python -m backend.records.main &
RECORDS_PID=$!

# Documents are optional: the RAG service runs only when they are on, starts
# again by itself if it stops, and nothing below waits for it or watches it, so
# its failure never takes the chat down.
run_rag() {
  child=""
  trap 'kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 0' TERM INT
  while true; do
    RAG_BIND=127.0.0.1:50054 RAG_DB_PATH="${RAG_DB_PATH:-/data/rag.db}" \
      RAG_FILES_DB_PATH="${RAG_FILES_DB_PATH:-/data/rag-files.db}" \
      python -m backend.rag.main &
    child=$!
    wait "$child" || true
    echo "The RAG service stopped; starting it again in 5 s." >&2
    sleep 5 &
    child=$!
    wait "$child" || true
  done
}
RAG_PID=""
case "${DOCUMENTS_ENABLED:-0}" in
  1|true|yes)
    run_rag &
    RAG_PID=$! ;;
esac

# Wait (max 60s) until auth and records accept connections before serving HTTP.
python - <<'PY'
import grpc
for port in (50053, 50052):
    grpc.channel_ready_future(grpc.insecure_channel(f"127.0.0.1:{port}")).result(timeout=60)
PY

# Client addresses for rate limits come from rate_limit.client_address, not
# from uvicorn's forwarded headers. Keep ONE worker (in-memory generation state).
uvicorn backend.orchestrator.main:app --host 0.0.0.0 --port "${PORT:-8000}" \
  --no-proxy-headers &
APP_PID=$!

trap 'kill "$AUTH_PID" "$SERVICE_PID" "$RECORDS_PID" "$APP_PID" $RAG_PID 2>/dev/null' TERM INT

# Exit as soon as any process dies.
while kill -0 "$AUTH_PID" 2>/dev/null && kill -0 "$SERVICE_PID" 2>/dev/null \
    && kill -0 "$RECORDS_PID" 2>/dev/null && kill -0 "$APP_PID" 2>/dev/null; do
  sleep 2
done
kill "$AUTH_PID" "$SERVICE_PID" "$RECORDS_PID" "$APP_PID" $RAG_PID 2>/dev/null || true
wait || true
exit 1
