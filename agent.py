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

from langchain_ollama import ChatOllama  # LangChain's chat-model wrapper around a locally running Ollama model
from langgraph.prebuilt import create_react_agent  # prebuilt LangGraph graph implementing the reason->act->observe loop
from tools import TOOLS  # [search_knowledge_base, check_inventory] from tools.py

LLM_MODEL = "llama3.2:3b" # must be a model that supports tool calling

# The model sees this on every turn -- it's the only place we tell it its role, what
# it's allowed to do, and the "never invent numbers" grounding rule.
SYSTEM_PROMPT = """You are an assistant for pharmacy staff at Babli Medical Stores.
You can look up stock/inventory information and search SOPs and drug information
documents. Always use the appropriate tool rather than guessing - never invent
stock numbers, expiry dates, or policy details. If a question needs both stock
data and policy/drug info, use both tools before answering. Keep answers concise
and cite which source (inventory or knowledge base) the information came from."""


def build_agent():
    # temperature=0 -> deterministic/least creative output, appropriate since this agent
    # must report facts (stock, dosage) rather than write freely.
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    # Wires the LLM + tool list + system prompt into a LangGraph agent: on each turn the
    # model can either call one of TOOLS or return a final answer; the graph loops until
    # the model stops calling tools.
    agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT)
    return agent


def ask(agent, question: str):
    # LangGraph agents take/return a "messages" list (the running conversation, including
    # any tool calls + tool results the model generated along the way).
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    final_message = result["messages"][-1]  # the last message in the list is the agent's final answer
    print(f"\nQ: {question}")
    print(f"A: {final_message.content}\n")
    return final_message.content


if __name__ == "__main__":
    agent = build_agent()  # build once; reused for every question below (rebuilding per-question would be wasteful)

    # Fixed demo questions so you see the agent pick tools deterministically before
    # trying your own; the 3rd one needs BOTH tools in a single turn.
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
            break  # Ctrl+C exits the loop cleanly instead of printing a stack trace
