from datetime import datetime, timedelta, timezone

from backend.agent_runtime import context
from models.chatlog import _reconstruct_llm_messages

WIB = timezone(timedelta(hours=7))
TS = int(datetime(2026, 11, 10, 13, 5, 42, tzinfo=WIB).timestamp() * 1000)


def test_stamp_format_uses_send_time_to_the_minute():
    assert context.message_stamp(TS) == "[Tue 2026-11-10 13:05 WIB]"


def test_apply_stamps_once_and_drops_annotation():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello", "_ts": TS},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "no time"},
    ]
    context.apply_message_stamps(messages, True)
    assert messages[1] == {"role": "user", "content": "[Tue 2026-11-10 13:05 WIB] hello"}
    assert messages[3]["content"] == "no time"
    context.apply_message_stamps(messages, True)  # no second stamp
    assert messages[1]["content"] == "[Tue 2026-11-10 13:05 WIB] hello"


def test_apply_stamps_disabled_only_drops_annotation():
    messages = [{"role": "user", "content": "hello", "_ts": TS}]
    context.apply_message_stamps(messages, False)
    assert messages == [{"role": "user", "content": "hello"}]


def test_apply_stamps_multimodal_text_part():
    messages = [{"role": "user", "_ts": TS,
                 "content": [{"type": "video_url", "video_url": {"url": "x"}},
                             {"type": "text", "text": "look"}]}]
    context.apply_message_stamps(messages, True)
    assert messages[0]["content"][1]["text"] == "[Tue 2026-11-10 13:05 WIB] look"


def test_rebuilt_history_is_byte_identical_across_turns():
    """The point of stamping from stored times: old messages never change."""
    entries = [
        {"type": "user", "content": "first", "ts": TS},
        {"type": "final", "content": "ok", "ts": TS + 1000},
        {"type": "system", "content": "[System/Task] reminder", "ts": TS + 60_000},
    ]
    turn1 = _reconstruct_llm_messages(entries)
    context.apply_message_stamps(turn1, True)
    later = entries + [{"type": "user", "content": "second", "ts": TS + 3_600_000}]
    turn2 = _reconstruct_llm_messages(later)
    context.apply_message_stamps(turn2, True)
    assert turn2[:len(turn1)] == turn1
    assert turn1[2]["content"] == "[Tue 2026-11-10 13:06 WIB] [System/Task] reminder"
    assert turn2[-1]["content"] == "[Tue 2026-11-10 14:05 WIB] second"


def _agent(**extra):
    agent = {"id": "stamp-test-agent", "system_prompt": "Base prompt",
             "inject_agent_id": False, "inject_datetime": True,
             "builtin_tools_enabled": False, "artifacts_enabled": False}
    agent.update(extra)
    return agent


def test_system_prompt_without_clock_when_messages_are_stamped(monkeypatch):
    monkeypatch.setattr(context, "_build_portal_info", lambda _agent_id: [])
    context._system_prompt_cache.clear()
    stamped = context.build_system_prompt(_agent(), message_stamps=True)
    assert context.DATETIME_LINE_PREFIX not in stamped
    assert context.MESSAGE_STAMP_NOTE in stamped
    legacy = context.build_system_prompt(_agent())
    assert context.DATETIME_LINE_PREFIX in legacy


def test_template_vars_still_render(monkeypatch):
    monkeypatch.setattr(context, "_build_portal_info", lambda _agent_id: [])
    context._system_prompt_cache.clear()
    prompt = context.build_system_prompt(_agent(system_prompt="Today is {{date}}"), message_stamps=True)
    assert "{{date}}" not in prompt
    assert context.MESSAGE_STAMP_NOTE not in prompt


def test_internal_keys_never_reach_the_provider(monkeypatch):
    from backend.llm_client import LLMClient

    sent = {}

    class _Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    def _post(url, json=None, **kwargs):
        sent.update(json)
        return _Resp()

    client = LLMClient({"base_url": "http://x/v1", "api_key": "k", "model_name": "m",
                        "provider": "test", "api_format": "openai"}, _allow_fallback=False)
    import backend.llm_client as llm_module
    monkeypatch.setattr(llm_module.requests, "post", _post, raising=False)
    monkeypatch.setattr(llm_module, "requests", llm_module.requests)
    client.chat_completion([{"role": "user", "content": "hi", "_ts": TS}])
    assert sent, "request was not sent through requests.post"
    assert all(not k.startswith("_") for m in sent["messages"] for k in m)
