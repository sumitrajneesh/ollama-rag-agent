"""
Step 1: Build the knowledge base.

Reads data/sop_returns.txt and data/drug_info.txt, splits them into chunks,
embeds them with a local Ollama embedding model, and persists them into a
local Chroma vector store on disk.

Run this once before starting the agent. Re-run it whenever the source docs change.
"""

from langchain_community.document_loaders import TextLoader  # reads a plain text file into LangChain "Document" objects
from langchain_text_splitters import RecursiveCharacterTextSplitter  # breaks long documents into small overlapping chunks
from langchain_ollama import OllamaEmbeddings  # turns text into vectors using a local Ollama embedding model
from langchain_community.vectorstores import Chroma  # local, file-based vector database (stores + searches embeddings)

# (file path, tag) pairs -- the tag gets stamped onto each chunk's metadata so
# search_knowledge_base (tools.py) can tell the model which source an answer came from.
DATA_FILES = [
    ("data/sop_returns.txt", "sop"),
    ("data/drug_info.txt", "drug_info"),
]

PERSIST_DIR = "./chroma_db"  # Chroma writes its index to this folder so it survives between runs
EMBEDDING_MODEL = "nomic-embed-text"  # pull with: ollama pull nomic-embed-text


def build_vectorstore():
    all_docs = []  # will hold every source file's content as LangChain Document objects, before chunking

    for path, source_type in DATA_FILES:
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()  # one Document per file (whole file content in .page_content)
        for d in docs:
            d.metadata["source_type"] = source_type  # tag so we know "sop" vs "drug_info" later
        all_docs.extend(docs)

    # Splits each document into ~500-character chunks (with 80 chars overlapping between
    # consecutive chunks, so a sentence cut at a chunk boundary isn't lost from both sides).
    # separators are tried in order: split on blank lines first, then newlines, then sentences, then words.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(all_docs)  # list of small Document chunks, ready to embed
    print(f"Loaded {len(all_docs)} documents -> split into {len(chunks)} chunks")

    # Wraps calls to the local Ollama embedding model -- turns each chunk of text into a vector of numbers.
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # Embeds every chunk and writes the resulting vectors + original text + metadata to disk at PERSIST_DIR.
    # This is the "build the knowledge base" step -- run once, re-run whenever data/ changes.
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    print(f"Vector store persisted to {PERSIST_DIR}")
    return vectorstore


if __name__ == "__main__":
    build_vectorstore()
