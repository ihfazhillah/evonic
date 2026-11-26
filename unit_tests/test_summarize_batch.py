import threading

from backend.agent_runtime import summarizer
from backend.llm_client import _normalize_system_messages
from models.chatlog import _SUMMARY_COUNT_TYPES


class _Chatlog:
    def __init__(self, n):
        self.entries = [{"type": "user" if i % 2 == 0 else "final", "content": f"m{i}", "ts": 1000 + i}
                        for i in range(n)]

    def count_entries(self, types=None):
        return len(self.entries)

    def get_all_for_session(self, types=None):
        return list(self.entries)

    def get_entries_between_ts(self, after, upto):
        return [e for e in self.entries if after < e["ts"] <= upto]


import pytest
from backend.agent_runtime import cache_mode


@pytest.fixture(autouse=True)
def _optimized(monkeypatch, request):
    mode = "original" if any(k in request.node.name for k in ("original", "batch_zero", "by_default")) else cache_mode.CACHE_OPTIMIZED
    monkeypatch.setattr(cache_mode, "resolve_cache_mode", lambda *a, **k: mode)


def _run(monkeypatch, n_entries, batch, summary_record=None):
    calls = []
    monkeypatch.setattr(summarizer.db, "get_summary", lambda *a, **k: summary_record)

    def _chat(**kwargs):
        calls.append(kwargs)
        return {"success": False, "error_type": "test"}  # stop before persisting
    monkeypatch.setattr(summarizer.llm_client, "chat_completion", _chat)
    agent = {"id": "a", "summarize_batch": batch}
    summarizer._do_summarize_jsonl(agent, "s", threading.Lock(), _Chatlog(n_entries),
                                   3, 5, _SUMMARY_COUNT_TYPES)
    return calls


def test_batch_zero_summarizes_every_turn(monkeypatch):
    assert _run(monkeypatch, 8, 0)


def test_batch_waits_for_enough_unsummarized_entries(monkeypatch):
    # 12 entries, tail 5 -> 7 before the tail (cut adjusted to 6 at a user entry).
    assert not _run(monkeypatch, 12, 20)
    assert _run(monkeypatch, 30, 20)


def test_batch_counts_only_entries_after_the_existing_summary(monkeypatch):
    record = {"summary": "old", "last_message_ts": 1000 + 20, "message_count": 21}
    assert not _run(monkeypatch, 40, 20, record)   # 14 new before the tail
    assert _run(monkeypatch, 50, 20, record)       # 24 new before the tail


def test_summary_message_stays_in_system_prompt_by_default():
    msg = summarizer.summary_message({"summary": "S"}, {"summarize_batch": 0})
    sent = _normalize_system_messages([{"role": "system", "content": "SYS"}, msg,
                                       {"role": "user", "content": "hi"}])
    assert sent[0] == {"role": "system", "content": "SYS\n\n## Prior conversation summary\nS"}


def test_batched_summary_goes_after_the_system_prompt():
    msg = summarizer.summary_message({"summary": "S"}, {"summarize_batch": 20})
    sent = _normalize_system_messages([
        {"role": "system", "content": "SYS"},
        {"role": "system", "content": "## Current User\nx"},  # inserted at 1 by the runtime
        msg,
        {"role": "assistant", "content": "continuing"},
        {"role": "user", "content": "hi"},
    ])
    assert sent[0] == {"role": "system", "content": "SYS\n\n## Current User\nx"}
    assert sent[1] == {"role": "user", "content": "[System]\n## Prior conversation summary\nS"}
    assert [m["role"] for m in sent[2:]] == ["assistant", "user"]


def test_original_mode_summarizes_every_turn(monkeypatch):
    assert _run(monkeypatch, 12, 20)


def test_original_mode_keeps_summary_in_system_prompt():
    msg = summarizer.summary_message({"summary": "S"}, {"summarize_batch": 20})
    assert "_late" not in msg
