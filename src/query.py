import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
import ollama

DB_DIR = Path("chroma_db")
COLLECTION_NAME = "ml_notes"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:3b"
TOP_K = 7


def retrieve_context(question: str, top_k: int = TOP_K) -> list[str]:
    if not DB_DIR.exists():
        raise FileNotFoundError(
            f"Vector DB not found at '{DB_DIR}'. Run 'python src/ingest.py' first."
        )

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    query_vector = embedder.encode([question], normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=query_vector,
        n_results=top_k,
        include=["documents"],
    )

    return results["documents"][0]


def generate_answer(question: str, chunks: list[str]) -> str:
    context_str = "\n\n---\n\n".join(chunks)

    prompt = f"""You are a concise, accurate ML research assistant.
Answer the user's question clearly and directly using ONLY the provided notes context below.
Do NOT include source tags, chunk numbers, file names, or metadata in your response.
If the context does not contain enough information, state clearly what is missing instead of guessing.

Context:
{context_str}

Question:
{question}
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"].strip()


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python src/query.py "Your question about your notes"')
        sys.exit(1)

    question = " ".join(sys.argv[1:]).strip()
    chunks = retrieve_context(question)
    answer = generate_answer(question, chunks)
    print(f"\n{answer}\n")


if __name__ == "__main__":
    main()   