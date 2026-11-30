from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "ml_notes"


def load_markdown_chunks(data_dir: Path, chunk_size: int = 500, overlap: int = 80):
    chunks = []
    metadatas = []
    ids = []

    md_files = sorted(data_dir.glob("*.md"))
    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8").strip()
        if not text:
            continue

        start = 0
        chunk_idx = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(chunk_text)
                metadatas.append({"source": md_file.name, "chunk": chunk_idx})
                ids.append(f"{md_file.stem}_chunk_{chunk_idx}")
                chunk_idx += 1
            start += max(1, chunk_size - overlap)

    return chunks, metadatas, ids


def main():
    chunks, metadatas, ids = load_markdown_chunks(DATA_DIR)
    if not chunks:
        print(f"No non-empty .md files found in {DATA_DIR}")
        return

    print(f"Loaded {len(chunks)} chunks from {len({m['source'] for m in metadatas})} file(s).")

    # Runs lightweight embedding model on CPU to keep VRAM free for Ollama
    embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()

    client = chromadb.PersistentClient(path=str(DB_DIR))
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(name=COLLECTION_NAME)
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )

    print(f"Indexed {len(chunks)} chunks into '{DB_DIR}' (collection: '{COLLECTION_NAME}').")


if __name__ == "__main__":
    main()