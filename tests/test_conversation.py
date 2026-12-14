import json

import pytest

from core.conversation import ConversationManager, build_conversation_prompt
from core.storage import ChatStorage


@pytest.fixture
def manager(tmp_path):
    return ConversationManager(ChatStorage(tmp_path / "chat_history.db"), context_message_limit=4)


def test_sessions_have_unique_ids_and_can_be_listed(manager):
    first = manager.create_session()
    second = manager.create_session()
    assert first != second
    assert {item["session_id"] for item in manager.list_sessions()} == {first, second}


def test_messages_persist_and_keep_order(manager):
    session_id = manager.create_session()
    manager.save_message(session_id, "user", "Hello")
    manager.save_message(session_id, "assistant", "Hi there")
    messages = manager.load_messages(session_id)
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert [message["content"] for message in messages] == ["Hello", "Hi there"]


def test_metadata_is_saved_as_json(manager):
    session_id = manager.create_session()
    manager.save_message(session_id, "assistant", "Answer", {"model": "llama3"})
    assert manager.load_messages(session_id)[0]["metadata"] == {"model": "llama3"}


def test_conversations_are_isolated(manager):
    first = manager.create_session()
    second = manager.create_session()
    manager.save_message(first, "user", "Private first conversation")
    manager.save_message(second, "user", "Separate second conversation")
    assert [m["content"] for m in manager.load_messages(first)] == ["Private first conversation"]
    assert [m["content"] for m in manager.load_messages(second)] == ["Separate second conversation"]


def test_context_is_bounded(manager):
    session_id = manager.create_session()
    for index in range(7):
        manager.save_message(session_id, "user", f"Message {index}")
    recent = manager.recent_context(session_id)
    assert len(recent) == 4
    assert recent[0]["content"] == "Message 3"
    assert recent[-1]["content"] == "Message 6"


def test_prompt_contains_recent_context_and_current_question():
    history = [
        {"role": "user", "content": "What is the leave policy?"},
        {"role": "assistant", "content": "Employees receive annual leave."},
    ]
    prompt = build_conversation_prompt("What about carry-forward?", history)
    assert "What is the leave policy?" in prompt
    assert "Employees receive annual leave." in prompt
    assert "Current user message: What about carry-forward?" in prompt


def test_rename_and_delete_session(manager):
    session_id = manager.create_session()
    assert manager.rename_session(session_id, "Updated title") is True
    assert manager.list_sessions()[0]["title"] == "Updated title"
    assert manager.delete_session(session_id) is True
    assert manager.load_messages(session_id) == []


def test_invalid_role_and_unknown_session_are_rejected(manager):
    with pytest.raises(ValueError):
        manager.save_message("missing", "user", "Hello")
    session_id = manager.create_session()
    with pytest.raises(ValueError):
        manager.save_message(session_id, "system", "Not allowed")


def test_first_user_message_sets_conversation_title(manager):
    session_id = manager.create_session()
    manager.save_message(session_id, "user", "Explain conversational memory")
    assert manager.list_sessions()[0]["title"] == "Explain conversational memory"
