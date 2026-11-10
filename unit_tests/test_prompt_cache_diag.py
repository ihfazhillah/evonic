import logging

import pytest

from backend import prompt_cache_diag as diag
from backend.llm_usage_events import usage_context


TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]


def _payload(messages, tools=TOOLS):
    return {"model": "m", "messages": messages, "tools": tools}


@pytest.fixture(autouse=True)
def _fresh():
    diag.reset()
    yield
    diag.reset()


BASE = [
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
]


def test_first_call_then_append_only_is_clean():
    first = diag.diagnose("k", _payload(BASE))
    assert first["reasons"] == ["first_call"]
    second = diag.diagnose("k", _payload(BASE + [{"role": "user", "content": "next"}]))
    assert second["reasons"] == []
    assert second["reused_parts"] == second["previous_parts"] == 4


def test_system_prompt_change_is_named():
    diag.diagnose("k", _payload(BASE))
    changed = [dict(BASE[0], content="You are an agent. 12:00:01")] + BASE[1:]
    result = diag.diagnose("k", _payload(changed))
    assert result["reasons"] == ["system_prompt_changed"]
    assert result["reused_parts"] == 1  # only the tools survived


def test_tools_change_is_named():
    diag.diagnose("k", _payload(BASE))
    result = diag.diagnose("k", _payload(BASE, tools=[]))
    assert result["reasons"] == ["tools_changed"]
    assert result["reused_parts"] == 0


def test_rewritten_history_names_the_message():
    diag.diagnose("k", _payload(BASE + [{"role": "user", "content": "more"}]))
    rewritten = [BASE[0], {"role": "system", "content": "## Agent State\nidle"}] + BASE[1:]
    result = diag.diagnose("k", _payload(rewritten))
    assert result["reasons"] == ["history_rewritten"]
    assert result["changed"] == "message 1 (system: '## Agent State')"


def test_shorter_history_counts_as_rewritten():
    diag.diagnose("k", _payload(BASE))
    result = diag.diagnose("k", _payload(BASE[:2]))
    assert result["reasons"] == ["history_rewritten"]
    assert result["reused_parts"] == 3


def test_anthropic_top_level_system():
    payload = {"system": "S1", "messages": BASE[1:], "tools": []}
    diag.diagnose("k", payload)
    result = diag.diagnose("k", dict(payload, system="S2"))
    assert result["reasons"] == ["system_prompt_changed"]


def test_conversations_are_keyed_by_usage_context():
    with usage_context(source="agent_turn", agent_id="a1", session_id="s1"):
        key = diag.conversation_key("m", _payload(BASE))
    assert key == "agent_turn|a1|s1|m"
    assert diag.conversation_key("m", _payload(BASE)).startswith("anon|")


def test_observe_logs_warning_on_structural_miss(caplog):
    caplog.set_level(logging.INFO, logger="backend.prompt_cache_diag")
    with usage_context(source="agent_turn", agent_id="a1", session_id="s1"):
        diag.observe("opencode_go", "glm", _payload(BASE), prompt_tokens=1000, cached_tokens=0)
        changed = [dict(BASE[0], content="other")] + BASE[1:]
        result = diag.observe("opencode_go", "glm", _payload(changed), prompt_tokens=1000, cached_tokens=10)
    assert result["reasons"] == ["system_prompt_changed"]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "prompt cache opencode_go agent_turn|a1|s1|glm" in warnings[0].getMessage()
    assert "cached=10 (1%)" in warnings[0].getMessage()


def test_observe_never_raises():
    assert diag.observe("p", "m", {"messages": object()}) is None
