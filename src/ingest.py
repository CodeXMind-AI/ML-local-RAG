from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "ml_notes"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks cleanly."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = start + chunk_size
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def get_collection() -> chromadb.Collection:
    """Initialize ChromaDB client and CPU embedding function matching query.py."""
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
        device="cpu",
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )


def ingest_notes(data_dir: Path = DATA_DIR) -> int:
    """Read .md notes from data/, chunk them, and store embeddings in ChromaDB."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Notes directory not found: {data_dir}")

    md_files = sorted(data_dir.rglob("*.md"))
    if not md_files:
        print(f"No .md files found in {data_dir}")
        return 0

    collection = get_collection()

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []

    for file_path in md_files:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_text(content)
        rel_source = str(file_path.relative_to(BASE_DIR)).replace("\\", "/")

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{rel_source}::chunk_{idx}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append(
                {
                    "source": rel_source,
                    "chunk_index": idx,
                }
            )

    if not documents:
        print("No non-empty chunks produced from .md files.")
        return 0

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )
    print(f"Ingested {len(documents)} chunks from {len(md_files)} files into '{COLLECTION_NAME}'.")
    return len(documents)


if __name__ == "__main__":
    ingest_notes()