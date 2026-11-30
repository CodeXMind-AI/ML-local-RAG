# ML Research Assistant (Local Notes RAG)

A lightweight local Retrieval-Augmented Generation (RAG) Q&A engine built for querying Machine Learning notes and paper summaries from clean Markdown (`.md`) files using local models.

## Features
- **Local & Private:** Uses ChromaDB for local vector storage, `SentenceTransformers` (`all-MiniLM-L6-v2`) on CPU for embeddings, and `Ollama` (`qwen2.5:7b`) for answer generation.
- **Grounded Answers:** Prompts the model to answer strictly from retrieved Markdown chunks and state when information is missing.
- **Source Citations:** Tracks the source filename and chunk index for retrieved context.

## Project Structure
```text
ml-research-assistant/
├── data/          # Markdown (.md) ML notes and paper summaries
├── src/           # Ingestion and querying scripts
├── requirements.txt
└── README.md