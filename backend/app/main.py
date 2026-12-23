"""FastAPI app: chat (adaptive RAG), ingestion, documents, runs.

Run ``uvicorn app.main:app --reload`` from ``backend/``.
With no keys and no Qdrant, the app still runs in degraded/demo mode:
in-memory retrieval + extractive answers, clearly labelled as such.

Auth: every /api/* data endpoint requires a Bearer access token
(see app/auth.py); / and /health stay public.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.auth import require_user, router as auth_router
from app.cache import build_cached_trace, get_response_cache
from app.config import settings
from app.db import (create_conversation, create_job, delete_document,
                    get_conversation_by_run, get_corpus_stats, get_document,
                    get_job, get_memory, init_db, list_conversations, list_pins,
                    list_documents, list_jobs, set_pin, update_job, upsert_memory)
from app.graph import run_adaptive_rag, run_adaptive_rag_stream
from app.memory import answer_from_memory, build_summary, is_memory_question
from app.guardrails import guardrail_status, normalize_roles
from app.jwt_tokens import require_jwt_secret
from app.run_store import get_run_trace, save_run_trace
from app.tracing import setup_tracing
from app.vectorstore import get_vector_store

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Adaptive RAG", version="1.0.0",
              description="Adaptive RAG: hybrid retrieval + LangGraph workflow "
                          "(Gemini default, Ollama fallback, extractive demo mode).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(auth_router)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    conversation_id: str | None = None
    # Prior turns ({role: "user"|"assistant", content: ...}) for
    # follow-up resolution; optional — standalone questions send none.
    history: list[dict] | None = None
    # Requesting user's role for guardrails (default "employee").
    # Retrieval is filtered to this role and the cache is keyed by it;
    # without it, one role's answer could be served to another.
    role: str = "employee"
    # Force the Tavily web-search fallback for this question even when
    # local documents answer (web chunks are merged with the local ones
    # and graded together). A forced search bypasses the cache lookup
    # so the web call actually happens; the fresh answer is still
    # stored, so a later identical question can hit the cache.
    web_search: bool = False


class IngestUrlRequest(BaseModel):
    url: str
    conversation_id: str | None = None
    # Guardrail access roles for the ingested document (e.g. ["exec"]).
    # None means public (["employee"]).
    access_roles: list[str] | None = None


async def _init_db_with_retry() -> None:
    """Connect to the database, retrying for ~90s.

    The database host's DNS is flaky on first boot (on Render it failed
    twice, then resolved 26s later), and one failed lookup used to kill
    the whole deploy. Retry with growing waits; give up loudly only
    after ~90s so a truly unreachable database still fails the deploy.
    """
    waits = [0, 2, 4, 8, 12, 16, 20, 24]
    last_error: Exception | None = None
    for attempt, wait in enumerate(waits, start=1):
        if wait:
            await asyncio.sleep(wait)
        try:
            await init_db()
            return
        except Exception as exc:  # noqa: BLE001 - any connect failure retries
            last_error = exc
            logger.warning("DB init failed (try %d/%d): %s",
                           attempt, len(waits), exc)
    if last_error is not None:
        raise last_error


@app.on_event("startup")
async def startup() -> None:
    await _init_db_with_retry()
    # Auth: refuse to boot without a JWT secret — issuing tokens nobody
    # can verify (or verifying with an empty secret) must fail loudly.
    # Set JWT_SECRET in the environment (Render) or backend/.env (local).
    require_jwt_secret()
    setup_tracing()
    store = get_vector_store()
    # A fresh/empty metadata DB must not see stale BM25 chunks left over
    # from a deleted database (the in-memory vector store is rebuilt empty
    # on every boot, but the BM25 file persists on disk).
    stats = await get_corpus_stats()
    if stats.get("documents_ingested", 0) == 0:
        store.bm25.clear()
    cache = get_response_cache()
    logger.info("Adaptive RAG started: store=%s (dim=%d), llm_provider=%s, "
                "embedding_provider=%s, response_cache=%s",
                store.mode, store.dim, settings.effective_llm_provider,
                settings.effective_embedding_provider, cache.mode)


@app.get("/")
def root() -> dict:
    return {"service": "adaptive-rag", "status": "ok",
            "docs": "/docs", "health": "/health",
            "llm_provider": settings.effective_llm_provider,
            "embedding_provider": settings.effective_embedding_provider}


@app.get("/health")
def health() -> dict:
    store = get_vector_store()
    return {"status": "ok", "qdrant": settings.QDRANT_URL, "store": store.mode,
            "collection": settings.QDRANT_COLLECTION, "dim": store.dim,
            "llm_provider": settings.effective_llm_provider,
            "embedding_provider": settings.effective_embedding_provider,
            "cache": get_response_cache().status(),
            "guardrails": guardrail_status()}


def _serve_cached(entry: dict, hit_type: str, question: str, corpus: dict,
                  serve_ms: float, similarity: float | None = None,
                  owner_id: str | None = None) -> dict:
    """Build the response payload for a cache hit (fresh run id + trace).

    The served trace has a single ``cache_hit`` step and zero LLM calls —
    this serving ran no retrieval and no generation. The original run
    stays inspectable via ``cached_from_run_id``.
    """
    run_id = str(uuid.uuid4())
    trace = build_cached_trace(question, run_id, corpus, entry, hit_type,
                               serve_ms, similarity)
    save_run_trace(trace, owner_id=owner_id)
    return {
        "answer": entry["answer"], "confidence": entry["confidence"],
        "sources": entry["sources"], "route": entry["route"],
        "retries": 0, "run_id": run_id, "trace": trace,
        "cached": True, "cache_hit_type": hit_type, "llm_calls": 0,
    }



async def _refresh_memory(owner_id: str) -> str:
    """Rebuild the rolling memory summary from recent turns and store
    it in Postgres. Best-effort: memory must never break chat."""
    try:
        turns = await list_conversations(owner_id=owner_id, limit=60)
        summary = build_summary(turns)
        await upsert_memory(owner_id, summary, len(turns))
        return summary
    except Exception as exc:  # noqa: BLE001
        logger.warning("Memory refresh failed (%s)", exc)
        return ""


async def _memory_answer(owner_id: str, question: str) -> dict:
    """Answer a memory-intent question from past-conversation
    summaries, labelled as memory (route=memory, no document
    sources). Backfills from existing conversation rows on first use,
    so chats from before memory existed are remembered too."""
    mem = await get_memory(owner_id)
    summary = (mem or {}).get("summary") or ""
    if not summary:
        summary = await _refresh_memory(owner_id)
    run_id = str(uuid.uuid4())
    answer = answer_from_memory(summary)
    trace = {"run_id": run_id, "question": question, "route": "memory",
             "steps": [{"step": "memory", "status": "done",
                        "detail": "Answered from cross-conversation memory, not documents"}],
             "llm_calls": [], "memory": {"used": True,
                                         "lines": len([l for l in summary.splitlines() if l.strip()])}}
    save_run_trace(trace, owner_id=owner_id)
    result = {"answer": answer, "confidence": 0.9 if summary else 0.5,
              "sources": [], "route": "memory", "retries": 0,
              "run_id": run_id, "trace": trace, "cached": False,
              "llm_calls": 0,
              "memory": {"used": True, "summary_lines": trace["memory"]["lines"]}}
    await create_conversation(question=question, answer=answer,
                              confidence=result["confidence"], sources=[],
                              run_id=run_id, trace=trace, owner_id=owner_id)
    return result

@app.post("/api/chat")
async def chat(req: ChatRequest, user: dict = Depends(require_user)) -> dict:
    owner_id = user["id"]
    if is_memory_question(req.question) and not req.history:
        return await _memory_answer(owner_id, req.question)
    pins = (await list_pins(owner_id, req.conversation_id)
            if req.conversation_id else [])
    corpus = await get_corpus_stats(owner_id=owner_id)
    cache = get_response_cache()
    documents = await list_documents(owner_id=owner_id)
    # Cache lookup first: an exact or semantic hit answers without
    # retrieval or any LLM call. Lookup is sync (Redis + embeddings),
    # so it runs off the event loop like the graph does. The lookup is
    # role-scoped (guardrails): an exec's cached answer must never
    # serve an employee, and vice versa. It is also owner-scoped: a
    # cached answer is only ever served back to the user who asked for
    # it, even for the identical question. A forced web search skips the
    # lookup so the web call actually happens.
    hit, hit_type, qemb, similarity = None, None, None, None
    if not req.web_search and not pins:
        lookup_started = time.perf_counter()
        hit, hit_type, qemb, similarity = await asyncio.to_thread(
            cache.lookup, req.question, req.history, documents, req.role,
            owner_id=owner_id)
        serve_ms = round((time.perf_counter() - lookup_started) * 1000, 1)
    if hit is not None and hit_type is not None:
        result = _serve_cached(hit, hit_type, req.question, corpus,
                               serve_ms, similarity, owner_id=owner_id)
        await create_conversation(
            question=req.question, answer=result["answer"],
            confidence=result["confidence"], sources=result["sources"],
            run_id=result["run_id"], trace=result["trace"],
            owner_id=owner_id)
        await _refresh_memory(owner_id)
        return result
    # The graph is synchronous (httpx + LangGraph); run it off the event loop.
    # A failure anywhere in the run (e.g. upstream AI quota) is a 503 with
    # a plain message, never a bare 500 — the run is logged for diagnosis.
    try:
        result = await asyncio.to_thread(
            run_adaptive_rag, req.question, corpus, req.history, req.role,
            req.web_search, owner_id=owner_id,
            pinned_document_ids=pins or None)
    except Exception as exc:  # noqa: BLE001 - surfaced as a 503, not a 500
        logger.exception("Chat run failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Almighty is temporarily unavailable (the AI provider is "
                   "rate-limited right now); please try again in a little while.")
    # Best-effort store: a failed cache write must never fail the answer.
    try:
        await asyncio.to_thread(cache.store, result, req.question,
                                req.history, documents, qemb, req.role,
                                owner_id=owner_id)
    except Exception as exc:  # noqa: BLE001 - caching must not break chat
        logger.warning("Response cache: store failed (%s)", exc)
    await create_conversation(
        question=req.question, answer=result["answer"],
        confidence=result["confidence"], sources=result["sources"],
        run_id=result["run_id"], trace=result["trace"], owner_id=owner_id)
    await _refresh_memory(owner_id)
    return {
        "answer": result["answer"], "confidence": result["confidence"],
        "sources": result["sources"], "route": result["route"],
        "retries": result["retries"], "run_id": result["run_id"],
        "trace": result["trace"],
        "cached": False,
        "llm_calls": len((result["trace"] or {}).get("llm_calls", [])),
    }


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request,
                      user: dict = Depends(require_user)) -> StreamingResponse:
    """SSE twin of POST /api/chat — same result, streamed as it happens.

    Events (``data: {...}\\n\\n``), see ``run_adaptive_rag_stream``:
    ``step`` (node running/done), ``token`` (LLM text delta),
    ``done`` (full result — answer, citations, trace, stats), ``error``.
    A ``: ping`` heartbeat comment is sent after 15s without an event, so
    long thinking chains keep the connection (and any proxy) alive instead
    of timing out. The conversation is persisted once the stream finishes.
    """
    owner_id = user["id"]
    if is_memory_question(req.question) and not req.history:
        mem_result = await _memory_answer(owner_id, req.question)

        async def memory_events():
            step = mem_result["trace"]["steps"][0]
            yield f"data: {json.dumps({'type': 'step', 'node': 'memory', 'step': 'memory', 'status': 'running'})}\n\n"
            yield f"data: {json.dumps({'type': 'step', 'node': 'memory', 'step': 'memory', 'status': 'done', 'detail': step.get('detail', ''), 'data': step})}\n\n"
            words = str(mem_result["answer"]).split(" ")
            for i in range(0, len(words), 8):
                chunk = " ".join(words[i:i + 8]) + (" " if i + 8 < len(words) else "")
                yield f"data: {json.dumps({'type': 'token', 'delta': chunk})}\n\n"
            yield f"data: {json.dumps({'type': 'done', **mem_result})}\n\n"

        return StreamingResponse(
            memory_events(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                     "Connection": "keep-alive"})
    pins = (await list_pins(owner_id, req.conversation_id)
            if req.conversation_id else [])
    corpus = await get_corpus_stats(owner_id=owner_id)
    cache = get_response_cache()
    documents = await list_documents(owner_id=owner_id)
    hit, hit_type, qemb, similarity = None, None, None, None
    if not req.web_search and not pins:
        lookup_started = time.perf_counter()
        hit, hit_type, qemb, similarity = await asyncio.to_thread(
            cache.lookup, req.question, req.history, documents, req.role,
            owner_id=owner_id)
        serve_ms = round((time.perf_counter() - lookup_started) * 1000, 1)
    if hit is not None and hit_type is not None:
        # Cache hit: same SSE shape as a live run (cache_hit step, token
        # chunks, done) so the frontend path is identical — just instant.
        cached = _serve_cached(hit, hit_type, req.question, corpus,
                               serve_ms, similarity, owner_id=owner_id)

        async def cached_events():
            try:
                step = cached["trace"]["steps"][0]
                running = {"type": "step", "node": "cache_hit",
                           "step": "cache_hit", "status": "running"}
                done_step = {"type": "step", "node": "cache_hit",
                             "step": "cache_hit", "status": "done",
                             "detail": step.get("detail", ""),
                             "duration_ms": step.get("duration_ms"),
                             "data": step}
                yield f"data: {json.dumps(running)}\n\n"
                yield f"data: {json.dumps(done_step)}\n\n"
                words = str(cached["answer"]).split(" ")
                for i in range(0, len(words), 8):
                    chunk = " ".join(words[i:i + 8])
                    if i + 8 < len(words):
                        chunk += " "
                    token = {"type": "token", "delta": chunk}
                    yield f"data: {json.dumps(token)}\n\n"
                done_event = {"type": "done", **cached}
                yield f"data: {json.dumps(done_event)}\n\n"
            finally:
                try:
                    await create_conversation(
                        question=req.question, answer=cached["answer"],
                        confidence=cached["confidence"],
                        sources=cached["sources"], run_id=cached["run_id"],
                        trace=cached["trace"], owner_id=owner_id)
                except Exception as exc:  # noqa: BLE001 - persistence must not break the stream
                    logger.warning("Could not persist cached conversation: %s", exc)

        return StreamingResponse(
            cached_events(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                     "Connection": "keep-alive"})
    events: queue.Queue = queue.Queue()
    done_payload: dict = {}

    def produce() -> None:
        try:
            run_adaptive_rag_stream(req.question, corpus, events.put,
                                    req.history, req.role, req.web_search,
                                    owner_id=owner_id,
                                    pinned_document_ids=pins or None)
        except Exception as exc:  # noqa: BLE001 - surfaced as an SSE error event
            logger.exception("Streaming run failed: %s", exc)
            events.put({"type": "error", "message": str(exc)})
        finally:
            events.put(None)

    async def generate_events():
        producer = asyncio.create_task(asyncio.to_thread(produce))
        try:
            while True:
                try:
                    event = await asyncio.wait_for(
                        asyncio.to_thread(events.get), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    if await request.is_disconnected():
                        break
                    continue
                if event is None:
                    break
                if event.get("type") == "done":
                    done_payload.update(event)
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            if done_payload:
                try:
                    await create_conversation(
                        question=req.question, answer=done_payload.get("answer", ""),
                        confidence=float(done_payload.get("confidence") or 0.0),
                        sources=done_payload.get("sources") or [],
                        run_id=done_payload.get("run_id", ""),
                        trace=done_payload.get("trace") or {},
                        owner_id=owner_id)
                    await _refresh_memory(owner_id)
                except Exception as exc:  # noqa: BLE001 - persistence must not break the stream
                    logger.warning("Could not persist streamed conversation: %s", exc)
                # Best-effort cache store so the next identical question
                # (or paraphrase) is served from the cache instead.
                # Role-scoped like the lookup (guardrails), and
                # owner-scoped like it too.
                try:
                    await asyncio.to_thread(
                        cache.store, dict(done_payload), req.question,
                        req.history, documents, qemb, req.role,
                        owner_id=owner_id)
                except Exception as exc:  # noqa: BLE001 - caching must not break the stream
                    logger.warning("Response cache: store failed (%s)", exc)
            # The producer thread finishes on its own once the run ends; do
            # not await it here — a disconnected client must not hang the response.
            if not producer.done():
                logger.info("SSE client left; streaming run continues in the background.")

    return StreamingResponse(
        generate_events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"})


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str, user: dict = Depends(require_user)) -> dict:
    owner_id = user["id"]
    trace = get_run_trace(run_id, owner_id=owner_id)
    if trace is not None:
        return {"run_id": run_id, "trace": trace}
    conv = await get_conversation_by_run(run_id, owner_id=owner_id)
    if conv is not None and conv.get("trace"):
        return {"run_id": run_id, "trace": conv["trace"],
                "conversation_id": conv["id"]}
    raise HTTPException(status_code=404, detail=f"No run trace found for id: {run_id}")


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB cap on file uploads


@app.post("/api/ingest", status_code=202)
async def ingest(request: Request, file: UploadFile = File(...),
                 access_roles: str | None = Form(None),
                 conversation_id: str | None = Form(None),
                 user: dict = Depends(require_user)) -> dict:
    """Queue a file ingest. ``access_roles`` is an optional JSON list or
    comma-separated string (e.g. ["exec"] or "hr,exec") tagging the
    document for guardrails; omitted means public (["employee"]).

    Files over 10 MB are rejected (413) — the whole file is read into
    memory and stored with the job, and the 512 MB Render container
    cannot take unbounded uploads.

    Returns 202 straight away with ``{job_id, status: "queued"}`` —
    the slow work (extract, chunk, embed) runs in the RQ worker. Poll
    ``GET /api/jobs/{job_id}`` for progress; the document appears in
    ``GET /api/documents`` once the job is done.
    """
    from app.db import create_job
    from app.jobs import enqueue_ingest_job

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".pdf", ".txt", ".md", ".markdown"):
        raise HTTPException(status_code=400,
                            detail=f"Unsupported file type: {suffix} (use .pdf, .txt or .md)")
    # Fast reject before reading the body: Content-Length covers the
    # whole multipart payload, so allow a small overhead margin.
    try:
        content_length = int(request.headers.get("content-length") or 0)
    except ValueError:
        content_length = 0
    if content_length > MAX_UPLOAD_BYTES + 65536:
        raise HTTPException(status_code=413,
                            detail="File is too large (max 10 MB).")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413,
                            detail="File is too large (max 10 MB).")
    roles = normalize_roles(_parse_roles_field(access_roles))
    job = await create_job(kind="file", title=Path(file.filename or "upload").stem,
                           source=file.filename or "upload",
                           file_data=data, file_name=file.filename or "",
                           meta={"access_roles": roles,
                                 "pin_conversation_id": conversation_id},
                           owner_id=user["id"])
    try:
        enqueue_ingest_job(job["job_id"])
    except Exception as exc:  # noqa: BLE001 - queue down: fail loudly, not silently
        logger.exception("Could not enqueue ingest job %s: %s", job["job_id"], exc)
        await update_job(job["job_id"], status="failed",
                         error="Ingest queue is unavailable; please try again.")
        raise HTTPException(status_code=503,
                            detail="Ingest queue is unavailable; please try again.")
    return {"job_id": job["job_id"], "status": "queued",
            "title": job["title"], "kind": "file"}


@app.post("/api/ingest-url", status_code=202)
async def ingest_url_endpoint(req: IngestUrlRequest,
                              user: dict = Depends(require_user)) -> dict:
    """Queue a URL ingest. Returns 202 with ``{job_id, status}`` —
    same polling contract as file ingest (see above)."""
    from app.db import create_job
    from app.jobs import enqueue_ingest_job

    url = (req.url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400,
                            detail="URL must start with http:// or https://")
    roles = normalize_roles(req.access_roles)
    job = await create_job(kind="url", title=url, source=url,
                           meta={"access_roles": roles,
                                 "pin_conversation_id": req.conversation_id},
                           owner_id=user["id"])
    try:
        enqueue_ingest_job(job["job_id"])
    except Exception as exc:  # noqa: BLE001 - queue down: fail loudly, not silently
        logger.exception("Could not enqueue URL ingest job %s: %s", job["job_id"], exc)
        await update_job(job["job_id"], status="failed",
                         error="Ingest queue is unavailable; please try again.")
        raise HTTPException(status_code=503,
                            detail="Ingest queue is unavailable; please try again.")
    return {"job_id": job["job_id"], "status": "queued",
            "title": url, "kind": "url"}


@app.get("/api/jobs/{job_id}")
async def get_job_endpoint(job_id: str,
                           user: dict = Depends(require_user)) -> dict:
    job = await get_job(job_id, owner_id=user["id"])
    if job is None:
        raise HTTPException(status_code=404, detail=f"No ingest job: {job_id}")
    return job


@app.get("/api/jobs")
async def list_jobs_endpoint(limit: int = 50,
                             user: dict = Depends(require_user)) -> dict:
    return {"jobs": await list_jobs(owner_id=user["id"],
                                    limit=max(1, min(limit, 200)))}


def _parse_roles_field(raw: str | None):
    """Parse the ingest access_roles form field: a JSON list
    (["exec"]) or a comma-separated string ("hr,exec"). None/"" means
    public. Invalid JSON falls back to comma-splitting."""
    if raw is None or not str(raw).strip():
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return raw


@app.get("/api/documents")
async def documents(user: dict = Depends(require_user)) -> dict:
    docs = await list_documents(owner_id=user["id"])
    corpus = await get_corpus_stats(owner_id=user["id"])
    return {"documents": docs, "corpus": corpus}


@app.get("/api/documents/{doc_id}")
async def get_document_endpoint(doc_id: str,
                                user: dict = Depends(require_user)) -> dict:
    """One document, only when it belongs to the requester — another
    user's document looks exactly like a missing one (404)."""
    doc = await get_document(doc_id, owner_id=user["id"])
    if doc is None:
        raise HTTPException(status_code=404,
                            detail=f"Document not found: {doc_id}")
    return doc


@app.delete("/api/documents/{doc_id}")
async def delete_doc(doc_id: str, user: dict = Depends(require_user)) -> dict:
    owner_id = user["id"]
    doc = await get_document(doc_id, owner_id=owner_id)
    if not await delete_document(doc_id, owner_id=owner_id):
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
    get_vector_store().delete_by_document(doc_id, owner_id=owner_id)
    # Any cached answer grounded in this document is now stale — drop it
    # eagerly (the lookup-time cited-doc check is the backstop).
    if doc is not None:
        try:
            dropped = await asyncio.to_thread(
                get_response_cache().invalidate_document, doc_id,
                doc.get("title", ""), doc.get("source", ""))
            if dropped:
                logger.info("Response cache: dropped %d entries citing "
                            "deleted document %s", dropped, doc_id)
        except Exception as exc:  # noqa: BLE001 - invalidation must not break delete
            logger.warning("Response cache: invalidation failed (%s)", exc)
    return {"deleted": doc_id}


@app.get("/api/conversations")
async def conversations(limit: int = 50,
                        user: dict = Depends(require_user)) -> dict:
    return {"conversations": await list_conversations(owner_id=user["id"],
                                                      limit=limit)}


@app.get("/api/memory")
async def memory_endpoint(user: dict = Depends(require_user)) -> dict:
    """The caller's cross-conversation memory summary (own rows only)."""
    mem = await get_memory(user["id"])
    if mem is None:
        summary = await _refresh_memory(user["id"])
        mem = await get_memory(user["id"]) or {"summary": summary,
                                               "turn_count": 0}
    return {"memory": mem}



class PinRequest(BaseModel):
    document_id: str
    pinned: bool = True


@app.get("/api/conversations/{conversation_key}/pins")
async def get_pins(conversation_key: str,
                   user: dict = Depends(require_user)) -> dict:
    return {"conversation_id": conversation_key,
            "pinned_document_ids": await list_pins(user["id"],
                                                   conversation_key)}


@app.post("/api/conversations/{conversation_key}/pins")
async def post_pin(conversation_key: str, req: PinRequest,
                   user: dict = Depends(require_user)) -> dict:
    doc = await get_document(req.document_id, owner_id=user["id"])
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    pins = await set_pin(user["id"], conversation_key,
                         req.document_id, req.pinned)
    return {"conversation_id": conversation_key,
            "pinned_document_ids": pins}
