# Running this project (Windows)

Two ways to use the agent: the original terminal loop (`agent.py`), or the
web UI (`api.py` + `react-ui/`).

## Prerequisites

1. **Ollama** — install from https://ollama.com, then pull the two models:
   ```
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
2. **Microsoft Visual C++ Redistributable** — required for chromadb's compiled
   bindings to load on Windows. Install via winget if you hit a
   `DLL load failed while importing chromadb_rust_bindings` error:
   ```
   winget install --id Microsoft.VCRedist.2015+.x64 -e
   ```
3. **PowerShell script execution** — Windows disables running local scripts
   by default, which blocks both `venv\Scripts\activate` and `npm run dev`
   (npm's launcher is a `.ps1` script). Fix once per user account:
   ```
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```
   (Prompts for confirmation — answer `Y`. Only affects your Windows user account.)

## Python setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python ingest.py            # builds the local Chroma vector store, run once
```

## Option A — terminal loop

```
venv\Scripts\activate
python agent.py
```

## Option B — web UI

Terminal 1 (backend):
```
venv\Scripts\activate
uvicorn api:app --reload --port 8000
```

Terminal 2 (frontend):
```
cd react-ui
npm install      # first time only
npm run dev
```

Open the URL Vite prints (usually http://localhost:5173, but it'll pick the
next free port like 5174 if 5173 is already in use — the backend's CORS is
configured to allow any `localhost:<port>` origin, so this just works).

## Notes

- `web-ui/` is an unfinished Angular scaffold (default placeholder page, not
  wired to the API) from an earlier experiment — `react-ui/` is the UI that's
  actually built out.
- `api.py` exposes a single `POST /api/chat` endpoint (`{"question": "..."}`
  in, `{"answer": "..."}` out), wrapping the same `build_agent()`/`ask()`
  logic as `agent.py`.
- Re-run `python ingest.py` whenever you edit files under `data/`.
