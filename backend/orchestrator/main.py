"""FastAPI orchestrator: WebSocket bridge to the internal gRPC ChatService."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import grpc
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.middleware import SlowAPIMiddleware
from slowapi.errors import RateLimitExceeded

# Before the backend imports: some of them read settings when imported.
load_dotenv(Path(__file__).resolve().parents[2] / ".env") # parents move upto 3 levels above

from shared_common.common.log import setup_logging  # noqa: E402

# At import, before uvicorn's first startup line, so every line uses our format.
setup_logging("orchestrator")

from backend.llm import gemini_keys, ports
from backend.orchestrator import admin, tracing, turns
from backend.orchestrator import health as health_line
from backend.orchestrator.embeddings_worker import EmbeddingWorker
from backend.orchestrator import proposals, records_client
from backend.orchestrator.llm_ports import RecordsAdapter
from backend.orchestrator.news_worker import NewsWorker
from backend.orchestrator.reminders_worker import ReminderWorker
from backend.generated import auth_pb2_grpc, chat_pb2_grpc, rag_pb2_grpc, records_pb2_grpc
from backend.orchestrator import (
    clear_cards,
    attachments, auth, books, conversations, documents, journal, memories, news, notes, record_proposals, records, reminders, tasks,
    trackers,
)
from backend.orchestrator.grpc_session import SessionStub
from backend.orchestrator.rag_client import RagClient
from backend.orchestrator.rate_limit import (
    client_address,
    default_limit_retry_after,
    limiter,
)
from backend.orchestrator.rpc_spans import AsyncSpans, SyncSpans
from backend.orchestrator.request_log import TRACE_HEADER, trace_requests
from backend.orchestrator.websocket import announce_title, websocket_endpoint

# Must match the service's limit: image uploads exceed gRPC's default 4 MiB.
GRPC_MESSAGE_OPTIONS = [
    ("grpc.max_receive_message_length", 8 * 1024 * 1024),
    ("grpc.max_send_message_length", 8 * 1024 * 1024),
]
DEFAULT_GRPC_TARGET = "127.0.0.1:50051"
TURN_THREADS = 64
DEFAULT_AUTH_TARGET = "127.0.0.1:50053"


@asynccontextmanager # before yield setup and yield cleanup
async def lifespan(app: FastAPI): # lifespan: manages the gRPC object and channel
    setup_logging("orchestrator")
    # Turns' blocking work (data port calls, checkpoints, tools) runs in threads:
    # as many as chat had for it, so a few slow turns cannot starve the rest.
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=TURN_THREADS))
    grpc_target = os.getenv("GRPC_TARGET", DEFAULT_GRPC_TARGET)
    # Plaintext on purpose: the service is on loopback (Render, local) or on the
    # private Compose network, with its port unpublished. The internal token and
    # session tokens cross these channels, so use TLS (grpc.aio.secure_channel, and a secure port on the
    # service) before GRPC_TARGET ever points across an untrusted network.
    if not os.getenv("INTERNAL_SERVICE_TOKEN"):
        raise RuntimeError("Set INTERNAL_SERVICE_TOKEN: services trust only that token.")
    # Off by default: then no thread runs and the channels are plain ones.
    tracer = tracing.from_env()
    timed = {"interceptors": [AsyncSpans()]} if tracer is not None else {}

    def sync_channel_to(target: str):
        plain = grpc.insecure_channel(target, options=GRPC_MESSAGE_OPTIONS)
        return plain if tracer is None else grpc.intercept_channel(plain, SyncSpans())

    channel = grpc.aio.insecure_channel(grpc_target, options=GRPC_MESSAGE_OPTIONS, **timed)
    app.state.grpc_stub = chat_pb2_grpc.ChatServiceStub(channel) # stub object of orchestrator
    # The auth service: sign-in, and whose session a cookie holds.
    auth_channel = grpc.aio.insecure_channel(os.getenv("AUTH_TARGET", DEFAULT_AUTH_TARGET), **timed)
    app.state.auth_stub = auth_pb2_grpc.AuthServiceStub(auth_channel)
    # The records service: journal entries and tracker records.
    records_channel = grpc.aio.insecure_channel(
        os.getenv("RECORDS_TARGET", records.DEFAULT_RECORDS_TARGET), options=GRPC_MESSAGE_OPTIONS,
        **timed)
    app.state.records_stub = records_pb2_grpc.RecordsServiceStub(records_channel)
    # The RAG service: uploaded documents. Connects on first use, so the app
    # starts and runs without it.
    rag_channel = grpc.aio.insecure_channel(
        os.getenv("RAG_TARGET", documents.DEFAULT_RAG_TARGET), options=GRPC_MESSAGE_OPTIONS,
        **timed)
    app.state.rag_stub = rag_pb2_grpc.RagServiceStub(rag_channel)
    # Turns run here (plan 3): Gemini is called from this process only. The
    # library's ports run in worker threads, so they use a synchronous channel.
    sync_channel = sync_channel_to(grpc_target)
    sync_stub = chat_pb2_grpc.ChatServiceStub(sync_channel)
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY: the web app runs the chat turns.")
    gemini_client = gemini_keys.client(turns.build_http_options())
    # Records holds notes, memories, tasks, journal entries, tracker records and
    # books (plan 2b); the library's ports and card answers run in threads.
    records_sync_channel = sync_channel_to(
        os.getenv("RECORDS_TARGET", records.DEFAULT_RECORDS_TARGET))
    records_sync = records_pb2_grpc.RecordsServiceStub(records_sync_channel)
    records_client.use(records_client.RecordsClient(records_sync))
    ports.set_default_records(RecordsAdapter())
    # The library's port to uploaded documents, only while they are switched on.
    rag_sync_channel = sync_channel_to(os.getenv("RAG_TARGET", documents.DEFAULT_RAG_TARGET))
    ports.set_default_documents(
        RagClient(rag_pb2_grpc.RagServiceStub(rag_sync_channel)) if documents.enabled() else None)
    # Card answers resume graph state kept in chat (its checkpoint RPCs).
    proposals.use(proposals.ChatBackend(sync_stub))
    app.state.turn_runner = turns.TurnRunner(
        chat_aio=app.state.grpc_stub, chat_sync=sync_stub, gemini_client=gemini_client,
        gemini_aio=gemini_client.aio, records_aio=app.state.records_stub,
        records_sync=records_sync, on_title=announce_title, tracer=tracer,
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    # Embeddings for search are made here too (the services call no outside API).
    embeddings = EmbeddingWorker.from_gemini(gemini_client, records_stub=records_sync)
    embeddings.start()
    reminders = ReminderWorker.from_env(records_sync)  # Web Push goes out from here too
    if reminders is not None:
        reminders.start()
    news = NewsWorker.from_env(gemini_client, records_sync)  # off unless NEWS_FEEDS is set
    if news is not None:
        news.start()
    app.state.workers = {"Search indexing": embeddings, "Task reminders": reminders,
                         "Daily news": news}  # None: switched off (the Usage page)
    if tracer is not None:
        tracer.start()
    every = health_line.interval()  # off unless HEALTH_LOG_SECONDS is set
    watching = asyncio.create_task(health_line.run(app.state, every)) if every else None
    logging.getLogger(__name__).info("Web app runs turns: %s tracing=%s", turns.startup_summary(),
                                     "on" if tracer is not None else "off")
    try:
        yield # pasue point to give handle to FastAPI
    finally:
        if watching is not None:
            watching.cancel()
            await asyncio.wait({watching})
        await app.state.turn_runner.drain()
        if tracer is not None:
            await asyncio.to_thread(tracer.stop)
        await asyncio.to_thread(embeddings.stop)
        if reminders is not None:
            await asyncio.to_thread(reminders.stop)
        if news is not None:
            await asyncio.to_thread(news.stop)
        ports.set_default_documents(None)
        rag_sync_channel.close()
        records_sync_channel.close()
        sync_channel.close()
        gemini_client.close()
        await rag_channel.close()
        await records_channel.close()
        await auth_channel.close()
        await channel.close()


app = FastAPI(title="chat-orchestrator", lifespan=lifespan)
app.state.vapid_public_key = os.getenv("VAPID_PUBLIC_KEY", "")

app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)

@app.middleware("http")  # HTTP only: WebSockets are not touched
async def default_rate_limit(request: Request, call_next):
    path = request.url.path
    if not path.startswith("/api/") or path == "/api/health":
        return await call_next(request)  # the page and its files are not counted
    retry_after = default_limit_retry_after(client_address(request))
    if retry_after is not None:
        return JSONResponse(
            {"detail": "Too many requests. Please slow down."},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
    return await call_next(request)


@app.middleware("http")
async def no_store_api(request: Request, call_next):
    """API answers depend on the session, so the browser must never reuse one.
    Seen live: a tab reopened with Ctrl+Shift+T replayed a cached 401 from
    /api/me and showed the login form. Routes that set their own caching
    (attachment downloads) keep it."""
    response = await call_next(request)
    if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
        response.headers["Cache-Control"] = "no-store"
    return response


# Outside the rate limit, so a 429 is traced and logged too.
app.middleware("http")(trace_requests)


# Added last = outermost, so even 429s carry CORS headers. Lets the frontend on
# another origin (e.g. app.example.com -> api.example.com) call the API with the
# session cookie. Same allow-list as the WebSocket origin check.
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(auth.ALLOWED_ORIGINS),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Content-Type", TRACE_HEADER],
    expose_headers=[TRACE_HEADER],  # so a user can quote it
)


@app.websocket("/ws") # frontend connects here
async def ws_chat(ws: WebSocket):
    # Cookie (same site) or single-use ?ticket= (frontend on another site).
    token = auth.websocket_session_token(ws)
    user_id = await auth.authenticate_websocket(ws, token)
    if user_id is None or not token:
        # Closing BEFORE accept() makes the handshake fail with HTTP 403.
        await ws.close(code=1008)  # 1008 = policy violation
        return
    stub = SessionStub(ws.app.state, token)
    await websocket_endpoint(
        ws,
        stub,
        user_id=user_id,
        revalidate_session=lambda: auth.authenticate_websocket(ws, token),
    )

@app.get("/api/health", include_in_schema=False)
async def health():
    """Liveness probe for the hosting platform (no auth, no gRPC call)."""
    return {"ok": True}


app.include_router(auth.router)  # must come BEFORE the "/" static mount
app.include_router(admin.router)
app.include_router(attachments.router)
app.include_router(conversations.router)
app.include_router(journal.router)
app.include_router(trackers.router)
app.include_router(books.router)
app.include_router(news.router)
app.include_router(documents.router)
app.include_router(record_proposals.router)
app.include_router(clear_cards.router)
app.include_router(memories.router)
app.include_router(notes.router)
app.include_router(tasks.router)
app.include_router(reminders.router)

# connect the frontend: the Vite build output (run `npm run build` in frontend/)
app.mount(
    "/",
    StaticFiles(directory="frontend/dist", html=True, check_dir=False),
    name="frontend",
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.orchestrator.main:app", host="0.0.0.0", port=8000, reload=True)


# got error about orchestrator.main about the imports
# another critical error was error about orchestrator directly accessing the database
# gives structure in such a way that it is convinent for the AI rather than me. eg: orchestrator tests instead of root test 