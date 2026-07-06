"""
Step 1: Build the knowledge base.

Reads data/sop_returns.txt and data/drug_info.txt, splits them into chunks,
embeds them with a local Ollama embedding model, and persists them into a
local Chroma vector store on disk.

Run this once before starting the agent. Re-run it whenever the source docs change.
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

DATA_FILES = [
    ("data/sop_returns.txt", "sop"),
    ("data/drug_info.txt", "drug_info"),
]

PERSIST_DIR = "./chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"  # pull with: ollama pull nomic-embed-text


def build_vectorstore():
    all_docs = []

    for path, source_type in DATA_FILES:
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        for d in docs:
            d.metadata["source_type"] = source_type
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(all_docs)
    print(f"Loaded {len(all_docs)} documents -> split into {len(chunks)} chunks")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    print(f"Vector store persisted to {PERSIST_DIR}")
    return vectorstore


if __name__ == "__main__":
    build_vectorstore()
