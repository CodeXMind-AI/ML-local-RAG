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
```

---

## Step-by-Step Setup & Usage

### Step 1: Prerequisites
1. Install **Python 3.10+** from [python.org](https://www.python.org/downloads/).
2. Install **Ollama** from [ollama.com](https://ollama.com/).
3. Open your terminal and download the local LLM (`qwen2.5:3b`):
   ```bash
   ollama pull qwen2.5:3b
   ```
   *(Make sure the Ollama service is running in the background before launching the app.)*

---

### Step 2: Clone the Repository
```bash
git clone [https://github.com/CodeXMind-AI/ML-local-RAG.git](https://github.com/CodeXMind-AI/ML-local-RAG.git)
cd ML-local-RAG
```

---

### Step 3: Create a Virtual Environment & Install Dependencies

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` first.)*

**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

### Step 4: Index Your Notes into ChromaDB
`chroma_db/` is generated locally and ignored by Git, so you must run the ingestion script once before launching the UI (and whenever you add or edit `.md` files in `data/`):

```bash
python src/ingest.py
```

---

### Step 5: Launch the Local Assistant
Start the Streamlit web interface:

```bash
python -m streamlit run app.py
```

Open the local URL shown in your terminal (usually `http://localhost:8501`) and ask any question grounded in your Machine Learning and Deep Learning notes.

---

## Tech Stack

- **LLM Runtime:** Ollama (`qwen2.5:3b`)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2` on CPU)
- **Vector Database:** ChromaDB (`PersistentClient`)
- **Frontend:** Streamlit