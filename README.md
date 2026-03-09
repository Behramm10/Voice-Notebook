# 🎙 Voice Notebook v2

A private, local AI-powered voice-to-text notebook. All audio stays on your machine — no cloud, no subscriptions.

**GPU-accelerated** via RTX 3050 (CUDA 12) · **Fully offline** · **Fast**

---

## Features

| Feature | Details |
|---|---|
| 🎙 **Live transcription** | Text appears every 4 s while you speak |
| 🔄 **Classic mode** | Record → stop → transcribe in one shot |
| 👥 **Speaker labels** | Diarization — labels Speaker 1 / Speaker 2 |
| 📖 **Chapter markers** | Auto-splits long recordings by silence gaps |
| 🌐 **Language selector** | 13 languages + auto-detect |
| 🕐 **Session timestamps** | One `── 12:50 AM ──` header per recording session |
| 📓 **Multiple notebooks** | Create, switch, rename, delete named notebooks |
| ✏️ **Rename notebooks** | Hover a notebook in sidebar → click ✏️ |
| 💾 **Auto-save** | Saves to disk every 60 s automatically |
| 🏷 **Tags** | Tag notebooks and filter by topic |
| 🔍 **Search** | Ctrl+F search with match count + navigation |
| ↩ **Undo** | Restore any of the last 5 transcription snapshots |
| 🤖 **AI Summarise** | One-click bullet-point summary via local Ollama LLM |
| � **Summary history** | View all past summaries from the current session |
| ✕ **Collapsible summary** | Close or scroll within the summary panel |
| �📄 **Export PDF** | One-click PDF export via jsPDF |
| 📝 **Export Word** | `.docx` export via python-docx — fully offline, no CDN |
| 🌙 **Dark / light mode** | Persistent theme preference |
| A+ **Font size** | Adjustable with A− / A+ buttons |
| ⌨️ **Keyboard shortcuts** | Full shortcut panel (press `?`) |
| 🪟 **Custom dialogs** | All prompts/confirms use styled in-app modals |

---

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA 12 drivers (falls back to CPU automatically)
- [Ollama](https://ollama.com) with `llama3` — **only needed for Summarise**

---

## Installation

```powershell
cd voice-notebook
pip install -r requirements.txt
```

**requirements.txt includes:**
- `faster-whisper` — local speech-to-text (CTranslate2 backend)
- `fastapi` + `uvicorn[standard]` — web server
- `python-multipart` — audio file uploads
- `httpx` — async HTTP client (for Ollama)
- `python-docx` — server-side Word (.docx) export

---

## Running

```powershell
# 1. Start the server
cd voice-notebook
uvicorn server:app --host 0.0.0.0 --port 8001

# 2. Open in browser
http://localhost:8001
```

> ⚠️ Always open the app at `http://localhost:8001`, **not** as a `file://` path — browsers block local API calls from file:// pages.

---

## Optional: AI Summarise

Requires [Ollama](https://ollama.com) running locally with llama3:

```powershell
# Install Ollama from https://ollama.com, then:
ollama pull llama3

# Start Ollama (run once per session)
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve
```

Once running, click **Summarise** in the app to get bullet-point summaries of your notes. Click **📜 History** to view all summaries generated in the current session.

---

## Keyboard Shortcuts

| Action | Shortcut |
|---|---|
| Toggle recording | `Space` |
| Search notes | `Ctrl+F` |
| Copy notes | `Ctrl+Shift+C` |
| Undo last transcription | `Ctrl+Z` |
| New notebook | `Ctrl+N` |
| Toggle theme | `Ctrl+Shift+T` |
| Shortcuts help | `?` |

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves `index.html` |
| `GET` | `/health` | Model status check |
| `POST` | `/transcribe` | Audio blob → transcribed text + speaker blocks |
| `POST` | `/transcribe/stream` | SSE streaming transcription |
| `POST` | `/summarise` | Forwards text to Ollama, returns bullet summary |
| `GET` | `/notebooks` | List all notebooks |
| `POST` | `/notebooks` | Create a new notebook |
| `GET` | `/notebooks/{file}` | Get notebook content |
| `PUT` | `/notebooks/{file}` | Save notebook content + tags |
| `PATCH` | `/notebooks/{file}/rename` | Rename a notebook |
| `DELETE` | `/notebooks/{file}` | Delete a notebook |
| `POST` | `/export/docx` | Generate and download a `.docx` file (offline) |

---

## Project Structure

```
voice-notebook/
├── server.py          # FastAPI backend — transcription, notebooks, Ollama, DOCX export
├── index.html         # Single-file frontend — all UI and logic
├── requirements.txt   # Python dependencies
├── notebooks/         # Auto-created — stores notebook JSON files
└── README.md
```

---

## Architecture

```
Browser (http://localhost:8001)
  │
  ├─ GET  /                    → serves index.html
  ├─ GET  /health              → model status check
  ├─ POST /transcribe          → audio blob → transcribed text + speaker blocks
  ├─ POST /transcribe/stream   → SSE streaming transcription
  ├─ POST /summarise           → forwards text to Ollama, returns bullet summary
  ├─ POST /export/docx         → server-side Word export via python-docx
  └─ CRUD /notebooks/{file}    → create / read / update / rename / delete notebooks
        │
        └─ faster-whisper (CUDA float16 or CPU int8 fallback)
        └─ Ollama llama3 (optional, port 11434)
        └─ python-docx (local, no internet required)
```

**GPU note:** On startup the server runs a 1-second silence test through Whisper on CUDA. If `cublas64_12.dll` or any CUDA 12 library is missing, it automatically falls back to CPU (int8) — transcription still works, just slower.

---

