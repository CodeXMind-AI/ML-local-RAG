import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
import ollama

DB_DIR = Path("chroma_db")
COLLECTION_NAME = "ml_notes"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:7b"
TOP_K = 3


def retrieve_context(question: str, top_k: int = TOP_K) -> list[dict]:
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
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        matches.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", -1),
                "distance": dist,
            }
        )
    return matches


def generate_answer(question: str, matches: list[dict]) -> str:
    context_blocks = []
    for item in matches:
        context_blocks.append(
           f"[Source: {item['source']} | Chunk {item['chunk_index']}]\n{item['text']}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a concise, accurate ML research assistant.
Answer the user's question using ONLY the provided notes context below.
If the context does not contain enough information, say clearly what is missing instead of guessing.
Cite the source file and chunk index when referencing facts.

Context:
{context_str}

Question:
{question}
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python src/query.py "Your question about your notes"')
        sys.exit(1)

    question = " ".join(sys.argv[1:]).strip()
    matches = retrieve_context(question)

    print("\n--- Retrieved Chunks ---")
    for item in matches:
        print(
            f"* {item['source']} (chunk {item['chunk_index']}, distance={item['distance']:.4f})"
        )

    print("\n--- Answer ---")
    answer = generate_answer(question, matches)
    print(answer)


if __name__ == "__main__":
    main()