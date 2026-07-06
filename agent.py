"""
Step 3: Run the agent.

Uses LangGraph's prebuilt ReAct agent pattern: the local Ollama model decides,
turn by turn, whether to call search_knowledge_base, check_inventory, both,
or just answer directly - then loops until it has enough to respond.

This is the same orchestration pattern (reason -> act -> observe -> repeat)
that the Go orchestrator will use with the Claude API for the real PharmEase
chatbot - just swapped to a local model + framework here so you can see the
mechanics without API costs.

Before running:
  ollama pull llama3.1        (or qwen2.5, mistral, etc - any tool-calling capable model)
  ollama pull nomic-embed-text
  python ingest.py            (builds the vector store once)

Then:
  python agent.py
"""

from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from tools import TOOLS

LLM_MODEL = "llama3.2:3b" # must be a model that supports tool calling

SYSTEM_PROMPT = """You are an assistant for pharmacy staff at Babli Medical Stores.
You can look up stock/inventory information and search SOPs and drug information
documents. Always use the appropriate tool rather than guessing - never invent
stock numbers, expiry dates, or policy details. If a question needs both stock
data and policy/drug info, use both tools before answering. Keep answers concise
and cite which source (inventory or knowledge base) the information came from."""


def build_agent():
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT)
    return agent


def ask(agent, question: str):
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    final_message = result["messages"][-1]
    print(f"\nQ: {question}")
    print(f"A: {final_message.content}\n")
    return final_message.content


if __name__ == "__main__":
    agent = build_agent()

    sample_questions = [
        "How much Paracetamol 500mg do we have in stock right now?",
        "Can a customer return an unopened insulin vial?",
        "What's the dosage for Amoxicillin and do we have any in stock?",
    ]

    for q in sample_questions:
        ask(agent, q)

    print("Type your own questions below (Ctrl+C to exit):")
    while True:
        try:
            user_q = input("> ")
            ask(agent, user_q)
        except KeyboardInterrupt:
            break
