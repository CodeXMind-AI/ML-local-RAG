from pathlib import Path
from typing import Any
import chromadb
from chromadb.utils import embedding_functions
import ollama

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "ml_notes"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:3b"
TOP_K = 7

SYSTEM_PROMPT = SYSTEM_PROMPT = """You are a precise AI research assistant.
Generate your answer strictly and exclusively from the provided context paragraphs and data—do not use outside knowledge, assumptions, or extrapolation. If the provided context does not contain enough information to answer the question, state clearly that the answer is not found in the provided context.
When the context does support an answer, explain the full question clearly, accurately, and thoroughly in a single well-structured paragraph."""


def get_collection() -> chromadb.Collection:
    """Initialize ChromaDB client and CPU embedding function."""
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
        device="cpu",
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )


def format_context(documents: list[str], metadatas: list[dict[str, Any]]) -> str:
    """Format retrieved chunks cleanly with source metadata."""
    blocks: list[str] = []
    for idx, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        source = meta.get("source", "unknown_source.md")
        blocks.append(f"[Chunk {idx} | Source: {source}]\n{doc}")
    return "\n\n---\n\n".join(blocks)


def query_notes(question: str, top_k: int = TOP_K) -> dict[str, Any]:
    """Retrieve top-k chunks and generate a grounded answer via Ollama."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return {
            "answer": "Please enter a question.",
            "sources": [],
        }

    collection = get_collection()
    results = collection.query(
        query_texts=[cleaned_question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not documents:
        return {
            "answer": "Not covered in the provided notes.",
            "sources": [],
        }

    context_text = format_context(documents, metadatas)
    user_prompt = f"""Context Notes:
{context_text}

Question:
{cleaned_question}"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.1},
    )

    answer_text = response["message"]["content"].strip()

    sources = [
        {
            "rank": i,
            "source": meta.get("source", "unknown_source.md"),
            "distance": round(float(dist), 4) if dist is not None else None,
            "snippet": doc[:240] + ("..." if len(doc) > 240 else ""),
        }
        for i, (doc, meta, dist) in enumerate(
            zip(documents, metadatas, distances), start=1
        )
    ]

    return {
        "answer": answer_text,
        "sources": sources,
    }