from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any
import streamlit as st

from src.query import EMBEDDING_MODEL, LLM_MODEL, TOP_K, query_notes

BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "chat_history.json"
WHISPER_MODEL_SIZE = "base"  # CPU/int8 to keep 4GB VRAM free for qwen2.5:3b


def create_new_session() -> dict[str, Any]:
    """Create a fresh conversation session."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    session_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
    return {
        "id": session_id,
        "title": f"Session · {now_str}",
        "messages": [],
    }


def load_history() -> list[dict[str, Any]]:
    """Load saved chat sessions from local JSON."""
    if HISTORY_FILE.exists():
        try:
            raw = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                valid_sessions: list[dict[str, Any]] = []
                for item in raw:
                    if isinstance(item, dict) and isinstance(item.get("messages"), list):
                        valid_sessions.append(
                            {
                                "id": str(item.get("id", datetime.now().strftime("%Y%m%d%H%M%S%f"))),
                                "title": str(item.get("title", "Saved Session")),
                                "messages": item["messages"],
                            }
                        )
                if valid_sessions:
                    return valid_sessions
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return [create_new_session()]


def save_history(sessions: list[dict[str, Any]]) -> None:
    """Persist chat sessions to local JSON."""
    try:
        HISTORY_FILE.write_text(
            json.dumps(sessions, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        st.toast(f"Could not save chat history: {exc}", icon="⚠️")


@st.cache_resource
def load_whisper_model() -> Any | None:
    """Load local faster-whisper model once on CPU."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        return WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    except ImportError:
        return None
    except Exception as exc:
        st.warning(f"Whisper model failed to initialize: {exc}")
        return None


def transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe recorded voice locally using faster-whisper."""
    model = load_whisper_model()
    if model is None:
        st.warning(
            "Local voice input requires `faster-whisper`. Install it in your active environment with: `pip install faster-whisper`"
        )
        return ""

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            tmp_path = Path(tmp.name)

        segments, _ = model.transcribe(str(tmp_path), beam_size=5)
        transcript = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
        return transcript
    except Exception as exc:
        st.error(f"Audio transcription error: {exc}")
        return ""
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def apply_calm_theme() -> None:
    """Apply calm, low-glare chat styling inspired by modern AI assistants."""
    st.set_page_config(
        page_title="Local ML Research Assistant",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #111317;
                color: #E6E8EC;
            }
            section[data-testid="stSidebar"] {
                background-color: #16191F;
                border-right: 1px solid #242933;
            }
            .stTextInput > div > div > input {
                background-color: #1A1E26;
                color: #F3F4F6;
                border: 1px solid #2C3340;
                border-radius: 12px;
                padding: 10px 14px;
            }
            .stButton > button {
                border-radius: 10px;
                border: 1px solid #2F3746;
                background-color: #1D222C;
                color: #E6E8EC;
                font-weight: 500;
            }
            .stButton > button:hover {
                border-color: #4B5870;
                background-color: #252C39;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def submit_prompt(prompt_text: str) -> None:
    """Append user prompt, run RAG query, save assistant reply, and persist history."""
    cleaned = prompt_text.strip()
    if not cleaned:
        return

    sessions: list[dict[str, Any]] = st.session_state.sessions
    active_idx: int = st.session_state.active_session_idx
    session = sessions[active_idx]

    if not session["messages"]:
        session["title"] = cleaned[:36] + ("..." if len(cleaned) > 36 else "")

    session["messages"].append({"role": "user", "content": cleaned})

    with st.spinner("Searching notes and generating grounded answer..."):
        try:
            result = query_notes(cleaned, top_k=TOP_K)
            answer_text = str(result.get("answer", "Not covered in the provided notes."))
            sources_list = result.get("sources", [])
            if not isinstance(sources_list, list):
                sources_list = []
        except Exception as exc:
            answer_text = f"Error running query: {exc}"
            sources_list = []

    session["messages"].append(
        {
            "role": "assistant",
            "content": answer_text,
            "sources": sources_list,
        }
    )
    save_history(sessions)


def main() -> None:
    apply_calm_theme()

    if "sessions" not in st.session_state:
        st.session_state.sessions = load_history()
    if "active_session_idx" not in st.session_state:
        st.session_state.active_session_idx = 0
    if "draft_input" not in st.session_state:
        st.session_state.draft_input = ""
    if "pending_draft_input" not in st.session_state:
        st.session_state.pending_draft_input = None
    if "last_audio_digest" not in st.session_state:
        st.session_state.last_audio_digest = None

    # Apply any pending programmatic input update BEFORE creating widgets
    if st.session_state.pending_draft_input is not None:
        st.session_state.draft_input = st.session_state.pending_draft_input
        st.session_state.pending_draft_input = None

    sessions: list[dict[str, Any]] = st.session_state.sessions
    active_idx = max(0, min(int(st.session_state.active_session_idx), len(sessions) - 1))
    st.session_state.active_session_idx = active_idx
    current_session = sessions[active_idx]

    # Sidebar: Chat History & System Info
    with st.sidebar:
        st.markdown("### 🧠 ML Research RAG")
        st.caption(f"LLM: `{LLM_MODEL}` · Embed: `{EMBEDDING_MODEL}` · Top-K: `{TOP_K}`")

        if st.button("＋ New Chat", use_container_width=True):
            sessions.insert(0, create_new_session())
            st.session_state.active_session_idx = 0
            st.session_state.pending_draft_input = ""
            save_history(sessions)
            st.rerun()

        st.markdown("---")
        st.markdown("**History**")

        for idx, sess in enumerate(sessions):
            is_current = idx == active_idx
            prefix = "▸ " if is_current else ""
            label = f"{prefix}{sess.get('title', 'Chat')}"
            if st.button(label, key=f"hist_{sess['id']}_{idx}", use_container_width=True):
                st.session_state.active_session_idx = idx
                st.rerun()

        st.markdown("---")
        if st.button("Clear All History", use_container_width=True):
            st.session_state.sessions = [create_new_session()]
            st.session_state.active_session_idx = 0
            save_history(st.session_state.sessions)
            st.rerun()

    # Main Chat Area
    st.markdown("## Local Notes Assistant")
    st.caption("Grounded strictly in your local ML/DL Markdown notes.")

    messages: list[dict[str, Any]] = current_session.get("messages", [])
    for msg in messages:
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            msg_sources = msg.get("sources")
            if role == "assistant" and isinstance(msg_sources, list) and msg_sources:
                with st.expander("Sources"):
                    for src in msg_sources:
                        if isinstance(src, dict):
                            rank = src.get("rank", "-")
                            source_name = src.get("source", "unknown_source.md")
                            distance = src.get("distance", "N/A")
                            snippet = src.get("snippet", "")
                            st.markdown(
                                f"**[{rank}] `{source_name}`** *(dist: {distance})*\n\n{snippet}"
                            )

    st.markdown("---")

    # Bottom Controls: Text Box + Arrow Send Button + Voice Input
    col_input, col_send, col_mic = st.columns([8, 1, 2], vertical_alignment="bottom")

    with col_mic:
        audio_input_fn = getattr(st, "audio_input", None)
        if callable(audio_input_fn):
            audio_val = audio_input_fn("Voice", label_visibility="collapsed")
            if audio_val is not None:
                audio_bytes = audio_val.getvalue()
                audio_digest = hashlib.sha256(audio_bytes).hexdigest()
                if audio_digest != st.session_state.last_audio_digest:
                    st.session_state.last_audio_digest = audio_digest
                    with st.spinner("Transcribing voice locally..."):
                        spoken_text = transcribe_audio(audio_bytes)
                    if spoken_text:
                        st.session_state.pending_draft_input = spoken_text
                        st.rerun()
        else:
            st.caption("Voice requires Streamlit 1.38+")

    with col_input:
        st.text_input(
            "Ask about your notes...",
            key="draft_input",
            label_visibility="collapsed",
            placeholder="Ask a question from your ML/DL notes...",
        )

    with col_send:
        send_clicked = st.button("➤", use_container_width=True, help="Send question")

    current_draft = str(st.session_state.get("draft_input", "")).strip()
    if send_clicked and current_draft:
        submit_prompt(current_draft)
        st.session_state.pending_draft_input = ""
        st.rerun()


if __name__ == "__main__":
    main()