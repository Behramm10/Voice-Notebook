"""
Voice Notebook — FastAPI Backend (Draft 2)
==========================================
New in Draft 2:
  - Real-time streaming transcription via Server-Sent Events
  - Speaker diarization (label Speaker 1, Speaker 2, …)
  - Language selector (force a specific language or auto-detect)
  - Chapter markers (auto topic-split long recordings)
  - AI summarisation via local Ollama LLM
  - Multiple notebooks stored as JSON files on disk
  - Auto-save API endpoints
  - Full REST API mode (POST audio → GET transcription)
  - Timestamps on every transcription block
"""

import asyncio
import glob
import json
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Windows DLL path fix — register CUDA 12 libraries installed via pip.
# ---------------------------------------------------------------------------
import site
for _site in site.getsitepackages():
    for _bin in glob.glob(os.path.join(_site, "nvidia", "*", "bin")):
        if os.path.isdir(_bin) and _bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = _bin + os.pathsep + os.environ["PATH"]
            os.add_dll_directory(_bin)

import uvicorn
import webbrowser
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).parent
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
NOTEBOOKS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
whisper_model: WhisperModel | None = None
_executor = ThreadPoolExecutor(max_workers=2)


# ---------------------------------------------------------------------------
# Lifespan: load model with CUDA smoke-test → CPU fallback
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global whisper_model
    import numpy as np

    cuda_ok = False
    try:
        log.info("Loading Whisper 'small' model on CUDA (float16)…")
        _test_model = WhisperModel("small", device="cuda", compute_type="float16")
        _silence = np.zeros(16000, dtype=np.float32)
        list(_test_model.transcribe(_silence)[0])
        whisper_model = _test_model
        cuda_ok = True
        log.info("✅  Whisper model verified on GPU (CUDA / float16)")
    except Exception as cuda_err:
        log.warning("⚠️  CUDA validation failed (%s). Falling back to CPU (int8).", cuda_err)

    if not cuda_ok:
        whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
        log.info("✅  Whisper model loaded on CPU (int8)")

    yield

    log.info("Shutting down — releasing Whisper model.")
    whisper_model = None
    _executor.shutdown(wait=False)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Voice Notebook API v2", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=BASE_DIR), name="static")


@app.get("/")
async def root():
    return FileResponse(BASE_DIR / "index.html")


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": whisper_model is not None}


# ---------------------------------------------------------------------------
# Transcription endpoint (standard — with diarization, language, timestamps)
# ---------------------------------------------------------------------------
@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),        # e.g. "en", "fr", None = auto
    diarize: bool = Form(False),                  # speaker labelling
    chapters: bool = Form(False),                 # auto chapter markers
):
    if whisper_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    suffix = os.path.splitext(audio.filename or "audio.webm")[1] or ".webm"
    tmp_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            content = await audio.read()
            tmp.write(content)

        log.info("Received audio: %d bytes → %s", len(content), tmp_path)

        def _transcribe():
            segs, info = whisper_model.transcribe(
                tmp_path,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
                language=language or None,
                word_timestamps=True,
            )
            segments = list(segs)
            return segments, info

        loop = asyncio.get_event_loop()
        segments, info = await loop.run_in_executor(_executor, _transcribe)

        blocks = []
        if diarize:
            # Simple heuristic diarization: detect speaker changes via long pauses
            speaker = 1
            last_end = 0.0
            for seg in segments:
                gap = seg.start - last_end
                if gap > 2.0 and last_end > 0:
                    speaker = 2 if speaker == 1 else 1
                blocks.append({
                    "speaker": f"Speaker {speaker}",
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                    "text": seg.text.strip(),
                })
                last_end = seg.end
        else:
            for seg in segments:
                blocks.append({
                    "speaker": None,
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                    "text": seg.text.strip(),
                })

        plain_text = " ".join(b["text"] for b in blocks).strip()

        # Chapter detection: split on long silences (>3s gap between segments)
        chapter_list = []
        if chapters and blocks:
            chapter_list.append({"at": blocks[0]["start"], "title": "Chapter 1"})
            ch = 1
            last_end = blocks[0]["end"]
            for b in blocks[1:]:
                if b["start"] - last_end > 3.0:
                    ch += 1
                    chapter_list.append({"at": b["start"], "title": f"Chapter {ch}"})
                last_end = b["end"]

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log.info("Transcribed (lang=%s): %s", info.language, plain_text[:100])

        return {
            "text": plain_text,
            "blocks": blocks,
            "chapters": chapter_list,
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "timestamp": timestamp,
        }

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Streaming transcription via Server-Sent Events
# ---------------------------------------------------------------------------
@app.post("/transcribe/stream")
async def transcribe_stream(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),
):
    if whisper_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    suffix = os.path.splitext(audio.filename or "audio.webm")[1] or ".webm"
    content = await audio.read()

    async def event_generator():
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = tmp.name
                tmp.write(content)

            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_event_loop()

            def _stream():
                segs, info = whisper_model.transcribe(
                    tmp_path,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500),
                    language=language or None,
                )
                for seg in segs:
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        json.dumps({"text": seg.text.strip(), "start": round(seg.start, 2)})
                    )
                loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel

            loop.run_in_executor(_executor, _stream)

            while True:
                item = await queue.get()
                if item is None:
                    yield "data: [DONE]\n\n"
                    break
                yield f"data: {item}\n\n"

        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# AI Summarisation via Ollama (local LLM)
# ---------------------------------------------------------------------------
@app.post("/summarise")
async def summarise(payload: dict):
    text = payload.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided.")

    try:
        import httpx
        prompt = (
            "Summarise the following transcription as concise bullet points. "
            "Be clear and direct.\n\nTranscription:\n" + text
        )
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "http://localhost:11434/api/generate",
                json={"model": "llama3", "prompt": prompt, "stream": False},
            )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail="Ollama returned an error.")
        result = resp.json().get("response", "").strip()
        return {"summary": result}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ollama unavailable: {e}")


# ---------------------------------------------------------------------------
# Notebook CRUD (multiple notebooks stored as JSON on disk)
# ---------------------------------------------------------------------------
def _nb_path(name: str) -> Path:
    safe = "".join(c for c in name if c.isalnum() or c in " _-").strip().replace(" ", "_")
    return NOTEBOOKS_DIR / f"{safe}.json"


@app.get("/notebooks")
async def list_notebooks():
    notebooks = []
    for f in sorted(NOTEBOOKS_DIR.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            notebooks.append({"name": data.get("name", f.stem), "file": f.stem})
        except Exception:
            pass
    return {"notebooks": notebooks}


@app.post("/notebooks")
async def create_notebook(payload: dict):
    name = payload.get("name", "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Name is required.")
    path = _nb_path(name)
    if path.exists():
        raise HTTPException(status_code=409, detail="Notebook already exists.")
    nb = {"name": name, "content": "", "created": datetime.now().isoformat(), "tags": []}
    path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return {"ok": True, "file": path.stem}


@app.get("/notebooks/{file}")
async def get_notebook(file: str):
    path = NOTEBOOKS_DIR / f"{file}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.put("/notebooks/{file}")
async def save_notebook(file: str, payload: dict):
    path = NOTEBOOKS_DIR / f"{file}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found.")
    nb = json.loads(path.read_text(encoding="utf-8"))
    nb["content"] = payload.get("content", nb["content"])
    nb["tags"] = payload.get("tags", nb.get("tags", []))
    nb["updated"] = datetime.now().isoformat()
    path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return {"ok": True}


@app.delete("/notebooks/{file}")
async def delete_notebook(file: str):
    path = NOTEBOOKS_DIR / f"{file}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found.")
    path.unlink()
    return {"ok": True}


@app.patch("/notebooks/{file}/rename")
async def rename_notebook(file: str, payload: dict):
    """Rename a notebook: updates the display name and moves the JSON file."""
    path = NOTEBOOKS_DIR / f"{file}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found.")
    new_name = payload.get("name", "").strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="Name is required.")
    new_path = _nb_path(new_name)
    if new_path.exists() and new_path != path:
        raise HTTPException(status_code=409, detail="A notebook with that name already exists.")
    nb = json.loads(path.read_text(encoding="utf-8"))
    nb["name"] = new_name
    nb["updated"] = datetime.now().isoformat()
    new_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    if new_path != path:
        path.unlink()
    return {"ok": True, "file": new_path.stem}


# ---------------------------------------------------------------------------
# DOCX export (server-side, fully offline — no CDN required)
# ---------------------------------------------------------------------------
@app.post("/export/docx")
async def export_docx(payload: dict):
    try:
        from docx import Document as DocxDocument
        from docx.shared import Pt, RGBColor
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="python-docx not installed. Run: pip install python-docx"
        )

    title = payload.get("title", "Voice Notebook").strip() or "Voice Notebook"
    content = payload.get("content", "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="No content to export.")

    doc = DocxDocument()
    doc.add_heading(title, level=1)
    ts_para = doc.add_paragraph(datetime.now().strftime("%Y-%m-%d %H:%M"))
    ts_para.runs[0].font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    ts_para.runs[0].font.size = Pt(9)
    doc.add_paragraph("")
    for line in content.split("\n"):
        doc.add_paragraph(line)

    import io
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    safe_title = "".join(c for c in title if c.isalnum() or c in " _-").strip().replace(" ", "_") or "notebook"
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{safe_title}.docx"'},
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import threading
    threading.Timer(2.0, lambda: webbrowser.open("http://localhost:8000")).start()
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
