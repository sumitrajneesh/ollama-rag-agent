"""
Step 2: Define the two tools the agent can call.

- search_knowledge_base: semantic search over SOPs / drug info (the RAG half)
- check_inventory: a safe, pre-built lookup function over inventory data
  (the structured-query half — same philosophy as the "pre-built safe query
  functions" approach we're using for the real PharmEase chatbot, not raw SQL/text-to-SQL)
"""

from pathlib import Path

import pandas as pd
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

BASE_DIR = Path(__file__).resolve().parent
PERSIST_DIR = str(BASE_DIR / "chroma_db")
EMBEDDING_MODEL = "nomic-embed-text"

_embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
_vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=_embeddings)

_inventory_df = pd.read_csv(BASE_DIR / "data" / "inventory.csv")


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search SOPs and drug information documents for relevant policy or
    medicine details. Use this for questions about procedures, dosage,
    storage requirements, contraindications, or return/refund policy.
    """
    results = _vectorstore.similarity_search(query, k=3)
    if not results:
        return "No relevant documents found."

    formatted = []
    for r in results:
        source = r.metadata.get("source_type", "unknown")
        formatted.append(f"[{source}] {r.page_content}")
    return "\n\n---\n\n".join(formatted)


@tool
def check_inventory(medicine_name: str) -> str:
    """
    Check current stock quantity, batch numbers, and expiry dates for a
    given medicine name. Use this for questions about stock levels,
    available batches, or expiry of a specific medicine.
    """
    matches = _inventory_df[
        _inventory_df["medicine_name"].str.contains(medicine_name, case=False, na=False)
    ]

    if matches.empty:
        return f"No inventory records found for '{medicine_name}'."

    lines = []
    total_qty = matches["quantity"].sum()
    lines.append(f"Total available quantity for '{medicine_name}': {total_qty}")
    for _, row in matches.iterrows():
        lines.append(
            f"- Batch {row['batch_number']}: qty={row['quantity']}, "
            f"expiry={row['expiry_date']}, storage={row['storage_type']}"
        )
    return "\n".join(lines)


TOOLS = [search_knowledge_base, check_inventory]
