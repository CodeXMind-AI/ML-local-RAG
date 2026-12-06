# ML & Deep Learning Local RAG Engine

A lightweight, local Retrieval-Augmented Generation (RAG) engine built for Machine Learning and Deep Learning notes, designed to run locally with clean, direct answers and strict grounding in your Markdown knowledge base.

## Architecture Overview
- **Knowledge Base (`data/`):** Local Markdown (`.md`) files covering Machine Learning and Deep Learning concepts.
- **Ingestion (`src/ingest.py`):** Loads Markdown files from `data/`, splits them into overlapping chunks, computes embeddings on CPU (`all-MiniLM-L6-v2`) to preserve GPU VRAM, and indexes them into a local ChromaDB store (`chroma_db/`).
- **Querying (`src/query.py`):** Embeds the user query on CPU, retrieves the top matching chunks from ChromaDB, and generates a grounded response locally via Ollama.

## Upgrades & Configuration
- **Generator LLM (`qwen2.5:3b`):** Switched `LLM_MODEL` in `src/query.py` to `qwen2.5:3b` via Ollama so generation runs reliably on 4 GB VRAM GPUs without CUDA initialization/runner errors while keeping responses fast and direct.
- **Retrieval Depth (`top_k = 7`):** Increased `top_k` from `3` to `7` in `src/query.py` to give the model broader multi-topic context across indexed notes while keeping prompt size balanced.

## Setup & Usage

### 1. Environment & Model Setup
1. Create and activate a Python virtual environment (`venv`) and install dependencies:
   ```powershell
   pip install -r requirements.txt