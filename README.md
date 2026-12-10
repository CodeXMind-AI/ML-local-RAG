# ML & Deep Learning Local RAG Engine

A lightweight, 100% local Retrieval-Augmented Generation (RAG) assistant built for **Machine Learning and Deep Learning** study and research notes. It runs offline on consumer hardware (tested on a 4 GB VRAM GPU) and answers questions strictly grounded in your local Markdown (`.md`) knowledge base with source citations.

---

## Key Features

- **100% Local & Private:** Runs completely offline using Ollama, ChromaDB, and local SentenceTransformers—no external API keys or cloud calls required.
- **VRAM-Efficient Design:** Embeddings run on CPU (`all-MiniLM-L6-v2`) so the full 4 GB GPU VRAM stays dedicated to local LLM generation (`qwen2.5:3b`).
- **Strict Grounding & Citations:** Retrieves the top `k = 7` relevant chunks from your notes and displays exact source files and chunk references beneath every answer.
- **Clean Text-Only Chat UI:** Distraction-free Streamlit interface (`app.py`) with persistent local chat history (`chat_history.json`, excluded from Git).
- **Modular Architecture:** Backend ingestion and querying (`src/`) are cleanly separated from the user interface (`app.py`).

---

## Project Structure

```text
ML-local-RAG/
├── app.py                  # Streamlit chat UI & local session history
├── requirements.txt        # Python dependencies
├── README.md               # Setup and architecture documentation
├── .gitignore              # Excludes venv/, chroma_db/, and chat_history.json
├── data/                   # Your Machine Learning & Deep Learning .md notes
└── src/
    ├── ingest.py           # Chunks .md notes and builds the local ChromaDB index
    └── query.py            # Retrieves top-k chunks and queries Ollama locally