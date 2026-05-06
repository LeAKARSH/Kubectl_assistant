"""
FastAPI backend for Kubectl Complete.
Wraps the existing main.py logic as REST endpoints consumed by the React UI.
"""
import sys
import os
import time
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Bootstrap: import shared state + functions from main.py
# We deliberately do NOT call initialize_components() at import time so the
# server starts fast.  It is called lazily on the first /generate request.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

import main as _core   # noqa: E402
from router import route_and_generate  # noqa: E402
from intent_classifier import classify_intent  # noqa: E402

app = FastAPI(title="Kubectl Complete API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy init guard
# ---------------------------------------------------------------------------
_init_lock = threading.Lock()
_initialized = False


def _ensure_init():
    global _initialized
    if _initialized:
        return
    with _init_lock:
        if not _initialized:
            _core.initialize_components()
            _initialized = True


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    query: str
    debug: bool = False


class GenerateResponse(BaseModel):
    message: str
    command: str
    reasoning: str
    clarify: str
    path: str          # "LLM" | "Rule" | "Mixed" | "Clarify" | "Document"
    response_kind: str  # "command" | "answer" | "clarify"
    elapsed: float
    slots: Optional[dict] = None


class FeedbackRequest(BaseModel):
    prompt: str
    command: str
    correction: Optional[str] = None   # None = thumbs-up, str = correction


class StatusResponse(BaseModel):
    model_loaded: bool
    rag_enabled: bool
    rag_available: bool
    rag_chunks: int
    label: str


class RagToggleRequest(BaseModel):
    enabled: bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/status", response_model=StatusResponse)
def get_status():
    model_loaded = (_core.model is not None and _core.tokenizer is not None)
    rag_available = _core.rag_collection is not None
    rag_chunks = _core.rag_collection.count() if rag_available else 0
    return StatusResponse(
        model_loaded=model_loaded,
        rag_enabled=_core.use_rag,
        rag_available=rag_available,
        rag_chunks=rag_chunks,
        label=(
            f"Model: {'Loaded' if model_loaded else 'Unavailable'} | "
            f"RAG: {'On' if (_core.use_rag and rag_available) else 'Off'} | "
            f"Chunks: {rag_chunks}"
        ),
    )


@app.post("/generate", response_model=GenerateResponse)
def generate_command(req: GenerateRequest):
    _ensure_init()
    start = time.time()
    intent = classify_intent(req.query)

    original = _core.rag_collection
    if not _core.use_rag:
        _core.rag_collection = None
    try:
        result = route_and_generate(req.query)
    finally:
        _core.rag_collection = original

    elapsed = time.time() - start
    raw_output = result.get("command", "")
    reasoning = result.get("reasoning", "")
    clarify = result.get("clarify", "")
    is_document_answer = intent == "document" and not clarify

    command = "" if is_document_answer else raw_output
    message = clarify if clarify else (raw_output if is_document_answer else "")

    if clarify:
        path = "Clarify"
        response_kind = "clarify"
    elif is_document_answer:
        path = "Document"
        response_kind = "answer"
    elif "LLM" in reasoning:
        path = "LLM"
        response_kind = "command"
    elif "Rule" in reasoning:
        path = "Rule"
        response_kind = "command"
    else:
        path = "Mixed"
        response_kind = "command"

    slots = None
    if req.debug:
        try:
            slots = _core.extract_slots(req.query)
        except Exception:
            slots = {}

    return GenerateResponse(
        message=message,
        command=command,
        reasoning=reasoning,
        clarify=clarify,
        path=path,
        response_kind=response_kind,
        elapsed=round(elapsed, 2),
        slots=slots,
    )


@app.post("/rag/toggle")
def rag_toggle(req: RagToggleRequest):
    _ensure_init()
    _core.use_rag = bool(req.enabled) and _core.rag_collection is not None
    rag_available = _core.rag_collection is not None
    if req.enabled and not rag_available:
        return {"success": False, "message": "RAG unavailable — index not loaded.", "use_rag": False}
    return {"success": True, "message": f"RAG {'enabled' if _core.use_rag else 'disabled'}.", "use_rag": _core.use_rag}


@app.post("/rag/rebuild")
def rag_rebuild():
    _ensure_init()
    try:
        new_col = _core.build_rag_db(force_rebuild=True)
        if new_col:
            _core.rag_collection = new_col
            _core.use_rag = True
            return {"success": True, "message": f"RAG rebuilt. Chunks: {new_col.count()}"}
        return {"success": False, "message": "Rebuild returned empty collection."}
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.post("/ingest")
async def ingest_file(file: UploadFile = File(...)):
    from ingestion import start_ingestion_thread, ingestion_status as _ing_status

    # Save to a temp location inside the project so paths resolve correctly
    tmp_dir = Path(__file__).parent / "_uploaded"
    tmp_dir.mkdir(exist_ok=True)
    dest = tmp_dir / file.filename
    data = await file.read()
    dest.write_bytes(data)

    start_ingestion_thread(str(dest))
    return {"message": f"Ingestion started for {file.filename}"}


@app.get("/ingest/status")
def ingest_status():
    from ingestion import ingestion_status as _ing_status
    return {
        "message": _ing_status.get("message", "Ready"),
        "complete": _ing_status.get("complete", False),
        "chunks": _ing_status.get("chunks", 0),
    }


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    _ensure_init()
    try:
        if req.correction and req.correction.strip():
            _core.log_feedback(req.prompt, req.command, req.correction.strip())
            return {"message": "Correction saved and injected into RAG memory."}
        else:
            _core.log_feedback(req.prompt, req.command, None)
            return {"message": "Marked as correct."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
def trigger_training(background_tasks: BackgroundTasks):
    import subprocess

    def _run():
        subprocess.run([sys.executable, "train_adapter.py"], check=False, cwd=str(Path(__file__).parent))

    background_tasks.add_task(_run)
    return {"message": "LoRA training started in background. Restart the server when complete to apply the new adapter."}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False)
