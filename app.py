import inspect
import json
from pathlib import Path
import streamlit as st
import src.query as query_module

# ==============================================================================
# Configuration & Constants
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "chat_history.json"

USER_AVATAR = "🧑"
ASSISTANT_AVATAR = "🤖"


# ==============================================================================
# Backend Adapter (Connects cleanly to src/query.py without ImportError)
# ==============================================================================
def call_rag_backend(question: str):
    """Automatically find and call the query function inside src/query.py."""
    preferred_names = [
        "answer_question",
        "query_notes",
        "query_rag",
        "ask_question",
        "run_query",
        "ask",
        "query",
    ]
    for name in preferred_names:
        fn = getattr(query_module, name, None)
        if callable(fn):
            return fn(question)

    # Fallback: pick the last public function defined inside src/query.py
    public_funcs = [
        fn
        for name, fn in inspect.getmembers(query_module, inspect.isfunction)
        if not name.startswith("_") and fn.__module__ == query_module.__name__
    ]
    if public_funcs:
        return public_funcs[-1](question)

    raise RuntimeError("No query function found inside src/query.py.")


# ==============================================================================
# Persistence Helpers
# ==============================================================================
def load_history(path: Path = HISTORY_FILE) -> list[dict]:
    """Load persisted chat history from JSON safely."""
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_history(messages: list[dict], path: Path = HISTORY_FILE) -> None:
    """Persist chat history to disk."""
    try:
        path.write_text(
            json.dumps(messages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        st.warning(f"Could not save chat history: {exc}")


# ==============================================================================
# UI Styling & Components
# ==============================================================================
def apply_page_config_and_styles() -> None:
    """Configure clean, modern, distraction-free chat styling."""
    st.set_page_config(
        page_title="Local ML Research Assistant",
        page_icon="🤖",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            /* Clean centered chat container */
            .block-container {
                padding-top: 2rem;
                padding-bottom: 6rem;
                max-width: 820px;
            }

            /* Smooth, well-spaced chat message cards */
            [data-testid="stChatMessage"] {
                padding: 1rem 1.2rem;
                border-radius: 14px;
                margin-bottom: 0.85rem;
                border: 1px solid rgba(128, 128, 128, 0.16);
                background-color: rgba(255, 255, 255, 0.02);
            }

            /* Clean sidebar border */
            [data-testid="stSidebar"] {
                border-right: 1px solid rgba(128, 128, 128, 0.18);
            }

            /* Polished Sources expander */
            .stExpander {
                margin-top: 0.65rem;
                border-radius: 10px;
                border: 1px solid rgba(128, 128, 128, 0.22);
            }

            /* Hide extra Streamlit footer clutter */
            footer {
                visibility: hidden;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources: list) -> None:
    """Render retrieved note citations neatly inside an expander."""
    if not sources:
        return

    with st.expander("Sources"):
        for idx, item in enumerate(sources, start=1):
            if isinstance(item, dict):
                src_name = item.get("source") or item.get("file") or f"Source {idx}"
                chunk_idx = item.get("chunk_index")
                snippet = item.get("snippet") or item.get("text") or item.get("content") or ""
                header = f"**{idx}. `{src_name}`**" + (
                    f" *(chunk {chunk_idx})*" if chunk_idx is not None else ""
                )
                st.markdown(header)
                if snippet:
                    st.caption(snippet.strip())
            else:
                st.markdown(f"{idx}. `{item}`")


def render_sidebar() -> None:
    """Render minimal, clean sidebar controls."""
    with st.sidebar:
        st.markdown("### 🧠 Local ML RAG")
        st.caption("100% Local Machine Learning & Deep Learning Research Assistant")

        if st.button("＋ New Chat", use_container_width=True, type="primary"):
            st.session_state.messages = []
            save_history([])
            st.rerun()

        st.divider()
        st.markdown("**System Architecture**")
        st.caption("• **LLM:** `qwen2.5:3b` (Ollama)")
        st.caption("• **Embeddings:** `all-MiniLM-L6-v2`")
        st.caption("• **Vector DB:** `ChromaDB`")
        st.caption("• **Mode:** Text-Only Grounded RAG")


def handle_prompt(prompt: str) -> None:
    """Process a user prompt, query local RAG, and render human + robot messages."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        return

    user_msg = {"role": "user", "content": cleaned_prompt}
    st.session_state.messages.append(user_msg)
    save_history(st.session_state.messages)

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(cleaned_prompt)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.spinner("Searching your ML/DL notes..."):
            try:
                result = call_rag_backend(cleaned_prompt)
                if isinstance(result, tuple):
                    answer_text, sources = result
                elif isinstance(result, dict):
                    answer_text = result.get("answer", "")
                    sources = result.get("sources", [])
                else:
                    answer_text = str(result)
                    sources = []

                st.markdown(answer_text)
                render_sources(sources)

                assistant_msg = {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                }
                st.session_state.messages.append(assistant_msg)
                save_history(st.session_state.messages)
            except Exception as exc:
                error_text = f"Error running query: {exc}"
                st.error(error_text)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_text,
                        "sources": [],
                    }
                )
                save_history(st.session_state.messages)


# ==============================================================================
# Main Entrypoint
# ==============================================================================
def main() -> None:
    apply_page_config_and_styles()

    if "messages" not in st.session_state:
        st.session_state.messages = load_history()

    render_sidebar()

    st.title("Local ML Research Assistant")
    st.caption("Ask deep questions grounded strictly in your local Machine Learning & Deep Learning notes.")

    # Empty state welcome hint when chat is fresh
    if not st.session_state.messages:
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            st.markdown(
                "Ready. Ask me any question about **Machine Learning** or **Deep Learning** from your local notes."
            )

    # Render full conversation history with Human & Robot avatars
    for msg in st.session_state.messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        avatar = USER_AVATAR if role == "user" else ASSISTANT_AVATAR

        with st.chat_message(role, avatar=avatar):
            st.markdown(content)
            if role == "assistant":
                render_sources(msg.get("sources", []))

    # Clean bottom text input only (no voice widgets)
    user_input = st.chat_input("Ask a question from your ML/DL notes...")
    if user_input:
        handle_prompt(user_input)
        st.rerun()


if __name__ == "__main__":
    main()