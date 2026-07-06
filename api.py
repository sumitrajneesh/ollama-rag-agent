"""
Step 4: expose the agent over HTTP so a UI (React, in react-ui/; there's also
an unfinished Angular scaffold in web-ui/) can call it.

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
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import build_agent, ask

app = FastAPI(title="Pharmacy RAG Agent API")

# Vite picks the next free port (5173, 5174, ...) if the default is taken,
# and Angular CLI defaults to 4200 -- allow any localhost dev server port
# rather than hardcoding one, browsers block cross-origin calls otherwise.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://localhost:\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)

_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    answer = ask(get_agent(), req.question)
    return ChatResponse(answer=answer)
