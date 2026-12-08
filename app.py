import json
from pathlib import Path
import tempfile
import streamlit as st
from faster_whisper import WhisperModel

from src.query import answer_question

# ==============================================================================
# Configuration & Constants
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "chat_history.json"

WHISPER_MODEL_SIZE = "base"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# 5-language selector mapping: Display Label -> Whisper ISO-639-1 language code
VOICE_LANGUAGES: dict[str, str] = {
    "English": "en",
    "Français": "fr",
    "العربية": "ar",
    "中文": "zh",
    "Deutsch": "de",
}

DEFAULT_LANGUAGE_LABEL = "English"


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
# Cached Models & Speech-to-Text
# ==============================================================================
@st.cache_resource(show_spinner="Loading local Whisper speech model...")
def get_whisper_model(
    model_size: str = WHISPER_MODEL_SIZE,
    device: str = WHISPER_DEVICE,
    compute_type: str = WHISPER_COMPUTE_TYPE,
) -> WhisperModel:
    """Load and cache WhisperModel once per process."""
    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
    )


def transcribe_audio_bytes(
    audio_bytes: bytes,
    language_code: str,
    file_suffix: str = ".wav",
) -> str:
    """Transcribe raw recorded audio bytes using faster-whisper in the chosen language."""
    if not audio_bytes:
        return ""

    model = get_whisper_model()
    tmp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = Path(tmp_file.name)

        segments, _ = model.transcribe(
            str(tmp_path),
            language=language_code,
            beam_size=5,
            vad_filter=True,
        )
        transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        return transcript
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ==============================================================================
# RAG / Chat Turn Execution
# ==============================================================================
def run_user_prompt(prompt: str, selected_language_label: str) -> None:
    """Append user prompt, query local RAG engine, display response + sources, and save."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        return

    user_msg = {
        "role": "user",
        "content": cleaned_prompt,
        "language": selected_language_label,
    }
    st.session_state.messages.append(user_msg)
    save_history(st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(cleaned_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching local notes & generating grounded answer..."):
            try:
                result = answer_question(cleaned_prompt)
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


def render_sources(sources: list) -> None:
    """Render retrieved note citations cleanly inside an expander."""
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


# ==============================================================================
# UI Layout & Styling
# ==============================================================================
def apply_page_config_and_styles() -> None:
    """Configure Streamlit page and calm assistant styling."""
    st.set_page_config(
        page_title="Local ML Research Assistant",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 5.5rem;
                max-width: 980px;
            }
            [data-testid="stSidebar"] {
                border-right: 1px solid rgba(128, 128, 128, 0.18);
            }
            .stExpander {
                border-radius: 10px;
                border: 1px solid rgba(128, 128, 128, 0.2);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize required session state keys safely."""
    if "messages" not in st.session_state:
        st.session_state.messages = load_history()
    if "pending_draft_input" not in st.session_state:
        st.session_state.pending_draft_input = ""
    if "last_audio_digest" not in st.session_state:
        st.session_state.last_audio_digest = None
    if "voice_language" not in st.session_state:
        st.session_state.voice_language = DEFAULT_LANGUAGE_LABEL


def render_sidebar() -> str:
    """Render sidebar controls and return selected voice language label."""
    with st.sidebar:
        st.title("Local ML Research")
        st.caption("Local RAG + Whisper STT (4GB VRAM friendly)")

        selected_lang = st.selectbox(
            "Voice Input Language",
            options=list(VOICE_LANGUAGES.keys()),
            index=list(VOICE_LANGUAGES.keys()).index(st.session_state.voice_language),
            key="voice_language",
            help="Select the spoken language for voice transcription.",
        )

        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            if st.button("New Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.pending_draft_input = ""
                st.session_state.last_audio_digest = None
                save_history([])
                st.rerun()
        with col2:
            if st.button("Clear Draft", use_container_width=True):
                st.session_state.pending_draft_input = ""
                st.rerun()

        st.divider()
        st.markdown("**Active Stack**")
        st.caption("LLM: `qwen2.5:3b` (Ollama)")
        st.caption("Embeddings: `all-MiniLM-L6-v2` (CPU)")
        st.caption(f"STT: `faster-whisper` (`{WHISPER_MODEL_SIZE}`, `{WHISPER_COMPUTE_TYPE}`)")

    return selected_lang


def main() -> None:
    apply_page_config_and_styles()
    init_session_state()
    selected_language_label = render_sidebar()
    selected_language_code = VOICE_LANGUAGES[selected_language_label]

    st.header("Local ML Research Assistant")
    st.caption(f"Voice transcription language: **{selected_language_label}** (`{selected_language_code}`)")

    # Render existing conversation history
    for msg in st.session_state.messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant":
                render_sources(msg.get("sources", []))

    # Voice input & draft preview row
    st.markdown("---")
    voice_col, draft_col = st.columns([1.2, 2.8], vertical_alignment="bottom")

    with voice_col:
        audio_input = st.audio_input(
            f"Speak in {selected_language_label}",
            key="mic_recorder",
        )

        if audio_input is not None:
            audio_bytes = audio_input.getvalue()
            audio_digest = hash(audio_bytes)
            if audio_digest != st.session_state.last_audio_digest:
                st.session_state.last_audio_digest = audio_digest
                with st.spinner(f"Transcribing ({selected_language_label})..."):
                    try:
                        transcript = transcribe_audio_bytes(
                            audio_bytes=audio_bytes,
                            language_code=selected_language_code,
                        )
                        if transcript:
                            st.session_state.pending_draft_input = transcript
                            st.rerun()
                        else:
                            st.warning("No speech detected in the recording.")
                    except Exception as exc:
                        st.error(f"Audio transcription error: {exc}")

    with draft_col:
        draft_text = st.text_area(
            "Transcribed / editable prompt",
            value=st.session_state.pending_draft_input,
            height=78,
            placeholder="Voice transcript appears here—edit if needed or send below...",
            key="draft_editor",
        )
        st.session_state.pending_draft_input = draft_text

        if st.button("Send Draft", type="primary", disabled=not draft_text.strip()):
            prompt_to_send = draft_text.strip()
            st.session_state.pending_draft_input = ""
            run_user_prompt(prompt_to_send, selected_language_label)
            st.rerun()

    # Standard bottom chat input
    typed_prompt = st.chat_input("Ask a question from your ML/DL notes...")
    if typed_prompt:
        run_user_prompt(typed_prompt, selected_language_label)
        st.rerun()


if __name__ == "__main__":
    main()