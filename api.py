"""
Step 4: expose the agent over HTTP so a UI (React, in react-ui/) can call it.

The agent itself (agent.py) is unchanged -- this just wraps build_agent()/ask()
in a small FastAPI app with one endpoint.

Before running:
  ollama pull llama3.2:3b
  ollama pull nomic-embed-text
  python ingest.py            (build the vector store once, if not already built)

Then:
  uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware  # lets the browser-based React app call this API from a different port
from pydantic import BaseModel  # request/response schemas -- FastAPI validates + documents these automatically

from agent import build_agent, ask

app = FastAPI(title="Pharmacy RAG Agent API")

# Vite picks the next free port (5173, 5174, ...) if the default is taken --
# allow any localhost dev server port rather than hardcoding one, since
# browsers block cross-origin calls otherwise.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://localhost:\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)

_agent = None  # module-level cache so the (slow) LangGraph agent is built once, on first request, not per-request


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


class ChatRequest(BaseModel):
    question: str  # expected JSON body: {"question": "..."}


class ChatResponse(BaseModel):
    answer: str  # JSON response shape: {"answer": "..."}


@app.get("/api/health")
def health():
    return {"status": "ok"}  # simple endpoint for the frontend/ops to check the server is up


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # Delegates to the same build_agent()/ask() used by the terminal loop in agent.py --
    # the HTTP layer here is just plumbing, no agent logic duplicated.
    answer = ask(get_agent(), req.question)
    return ChatResponse(answer=answer)
