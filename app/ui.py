from pathlib import Path
import sys

import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.conversation import ConversationManager, build_conversation_prompt
from core.storage import ChatStorage
from core.legacy_wrapper import CappedOllamaClient

st.set_page_config(page_title="AI Copilot", page_icon="💬", layout="wide")
st.title("AI Copilot")
st.caption("Your local AI assistant with saved conversation history.")


@st.cache_resource
def get_storage():
    return ChatStorage(ROOT / "data" / "chat_history.db")


@st.cache_resource
def get_conversation_manager():
    return ConversationManager(get_storage(), context_message_limit=10)


@st.cache_resource
def get_client():
    return CappedOllamaClient(model_name="llama3")


@st.cache_data
def get_system_prompt():
    prompt_path = ROOT / "prompts" / "v1_system.yaml"
    with prompt_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    return config.get("system_prompt", "")


manager = get_conversation_manager()

if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = manager.create_session()


def start_new_chat():
    st.session_state.active_conversation_id = manager.create_session()


def select_chat(session_id: str):
    st.session_state.active_conversation_id = session_id


with st.sidebar:
    st.header("Conversations")
    if st.button("＋ New chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    sessions = manager.list_sessions()
    active_id = st.session_state.active_conversation_id

    if not sessions:
        st.caption("No saved conversations yet.")
    else:
        for session in sessions:
            title = session["title"] or "New chat"
            button_label = ("● " if session["session_id"] == active_id else "") + title
            if st.button(
                button_label,
                key=f"open_{session['session_id']}",
                use_container_width=True,
            ):
                select_chat(session["session_id"])
                st.rerun()

    st.divider()
    active_session = next(
        (item for item in sessions if item["session_id"] == active_id), None
    )
    if active_session:
        with st.expander("Manage selected chat"):
            with st.form("rename_chat_form"):
                new_title = st.text_input(
                    "Conversation title", value=active_session["title"]
                )
                rename_submitted = st.form_submit_button("Rename conversation")
            if rename_submitted:
                try:
                    manager.rename_session(active_id, new_title)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

            if st.button("Delete conversation", type="secondary", use_container_width=True):
                manager.delete_session(active_id)
                st.session_state.active_conversation_id = manager.create_session()
                st.rerun()

    st.caption("Recent context sent to the model: up to 10 messages.")

active_id = st.session_state.active_conversation_id
messages = manager.load_messages(active_id)

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        metadata = message.get("metadata") or {}
        metrics = metadata.get("metrics")
        if message["role"] == "assistant" and metrics:
            st.caption(
                f"Latency: {metrics.get('latency_ms', 0):.2f} ms · "
                f"Tokens: {metrics.get('simulated_prompt_tokens', 0)} in / "
                f"{metrics.get('simulated_completion_tokens', 0)} out"
            )

user_input = st.chat_input("Ask the copilot...")

if user_input and user_input.strip():
    question = user_input.strip()
    manager.save_message(active_id, "user", question)

    with st.chat_message("user"):
        st.markdown(question)

    prior_history = manager.load_messages(active_id)[:-1]
    prompt = build_conversation_prompt(question, prior_history, max_messages=10)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = get_client().generate(prompt, get_system_prompt())
                if "error" in result:
                    st.error(result["error"])
                else:
                    response_text = result.get("text", "").strip()
                    if response_text:
                        st.markdown(response_text)
                        metrics = result.get("metrics", {})
                        st.caption(
                            f"Latency: {metrics.get('latency_ms', 0):.2f} ms · "
                            f"Tokens: {metrics.get('simulated_prompt_tokens', 0)} in / "
                            f"{metrics.get('simulated_completion_tokens', 0)} out"
                        )
                        manager.save_message(
                            active_id,
                            "assistant",
                            response_text,
                            metadata={"model": "llama3", "metrics": metrics},
                        )
                    else:
                        st.error("The model returned an empty response.")
            except Exception as exc:
                st.error(f"Could not generate a response: {exc}")
