from backend.agent_runtime.context_log import ContextLog, UPDATE_HEADER
from backend.agent_runtime.runtime import WRAPPER_PREFIX, _apply_wrapper_prefix


def _base():
    return [{"role": "system", "content": "SYS"},
            {"role": "user", "content": "do the task"}]


def test_sections_are_appended_once_and_old_copies_never_change():
    log = ContextLog()
    messages = _base()
    assert log.sync(messages, {"agent_state": "## Agent State\nmode: plan"})
    assert messages[-1] == {"role": "system", "content": "## Agent State\nmode: plan"}
    snapshot = [dict(m) for m in messages]

    # Unchanged on the next iteration: nothing appended.
    messages.append({"role": "assistant", "content": "", "tool_calls": []})
    assert not log.sync(messages, {"agent_state": "## Agent State\nmode: plan"})

    # Changed: a new message at the end, the earlier one untouched.
    assert log.sync(messages, {"agent_state": "## Agent State\nmode: execute"})
    assert messages[:len(snapshot)] == snapshot
    assert messages[-1]["content"] == f"{UPDATE_HEADER}\n\n## Agent State\nmode: execute"


def test_only_changed_sections_are_resent():
    log = ContextLog()
    messages = _base()
    log.sync(messages, {"agent_state": "S1", "skill:a": "## Skill Context: a\n\nA"})
    assert messages[-1]["content"] == "S1\n\n## Skill Context: a\n\nA"
    log.sync(messages, {"agent_state": "S2", "skill:a": "## Skill Context: a\n\nA"})
    assert messages[-1]["content"] == f"{UPDATE_HEADER}\n\nS2"


def test_removed_section_is_announced_once():
    log = ContextLog()
    messages = _base()
    log.sync(messages, {"skill:a": "## Skill Context: a\n\nA"})
    assert log.sync(messages, {}, removed_text={"skill:a": "## Skill Context: a\n\n(unloaded)"})
    assert messages[-1]["content"].endswith("## Skill Context: a\n\n(unloaded)")
    assert not log.sync(messages, {})


def test_full_skill_text_is_kept_not_replaced_by_a_receipt():
    log = ContextLog()
    messages = _base()
    skill = "## Skill Context: a\n\nFull instructions"
    for _ in range(3):
        log.sync(messages, {"skill:a": skill})
    assert [m["content"] for m in messages if m["role"] == "system"][1:] == [skill]


def test_old_wrapped_messages_get_the_plain_prefix(monkeypatch):
    import random
    monkeypatch.setattr(random, "random", lambda: 0.0)  # always pick a skill reminder
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "an earlier request with words", "_wrapped": True},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "the current request with words"},
    ]
    _apply_wrapper_prefix(messages, True, is_stale=True, loaded_skills_count=2)
    assert messages[1]["content"] == WRAPPER_PREFIX + "an earlier request with words"
    assert messages[3]["content"] != WRAPPER_PREFIX + "the current request with words"
    assert messages[3]["content"].endswith("the current request with words")


def test_cache_optimized_wrapper_is_stable_and_returns_notes(monkeypatch):
    import random
    monkeypatch.setattr(random, "random", lambda: 0.0)
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "ok", "_wrapped": True},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "the current request with words"},
    ]
    note = _apply_wrapper_prefix(msgs, True, is_stale=True, loaded_skills_count=2,
                                 cache_optimized=True)
    assert msgs[1]["content"] == "ok"
    assert msgs[3]["content"] == WRAPPER_PREFIX + "the current request with words"
    assert "STALENESS NOTICE" in note and "[SKILL" in note


def test_original_mode_returns_no_note():
    msgs = [{"role": "user", "content": "the current request with words"}]
    assert _apply_wrapper_prefix(msgs, True, is_stale=True) is None
    assert "STALENESS NOTICE" in msgs[0]["content"]
