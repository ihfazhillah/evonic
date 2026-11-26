import json

from backend.agent_runtime import cache_mode


class FakeDB:
    def __init__(self, models, agent_state=None, session_state=None, agent_model=None):
        self.models = models
        self.agent_state = agent_state
        self.session_state = session_state
        self.agent_model = agent_model

    def get_model_by_id(self, mid):
        return self.models.get(mid)

    def get_agent_state(self, agent_id):
        return json.dumps(self.agent_state) if self.agent_state else None

    def get_session_state(self, session_id, agent_id=None):
        return json.dumps(self.session_state) if self.session_state else None

    def get_agent_model(self, agent_id):
        return self.agent_model

    def get_default_model(self):
        return self.agent_model


OPT = {"id": "opt", "prompt_cache_mode": "cache_optimized", "enabled": 1}
ORIG = {"id": "orig", "prompt_cache_mode": "original", "enabled": 1}
LEGACY = {"id": "legacy", "enabled": 1}


def test_normalize_unknown_is_original():
    assert cache_mode.normalize("x") == "original"
    assert cache_mode.mode_of(LEGACY) == "original"
    assert cache_mode.mode_of(None) == "original"


def test_agent_model():
    db = FakeDB({"opt": OPT})
    assert cache_mode.resolve_cache_mode({"id": "a", "model_id": "opt"}, db=db) == "cache_optimized"


def test_fallback_model_wins():
    db = FakeDB({"opt": OPT, "orig": ORIG}, agent_state={"active_fallback_model_id": "orig"})
    assert cache_mode.resolve_cache_mode({"id": "a", "model_id": "opt"}, db=db) == "original"


def test_disabled_fallback_ignored():
    db = FakeDB({"opt": OPT, "orig": {**ORIG, "enabled": 0}},
                agent_state={"active_fallback_model_id": "orig"})
    assert cache_mode.resolve_cache_mode({"id": "a", "model_id": "opt"}, db=db) == "cache_optimized"


def test_session_override_wins():
    db = FakeDB({"opt": OPT, "orig": ORIG}, session_state={"model_override_id": "opt"},
                agent_state={"active_fallback_model_id": "orig"})
    assert cache_mode.resolve_cache_mode({"id": "a", "model_id": "orig"}, "s1", db=db) == "cache_optimized"


def test_default_model_when_unset():
    db = FakeDB({}, agent_model=OPT)
    assert cache_mode.resolve_cache_mode({"id": "a"}, db=db) == "cache_optimized"


def test_explicit_model():
    assert cache_mode.resolve_cache_mode({"id": "a"}, model=ORIG, db=FakeDB({})) == "original"


def test_summary_batch_follows_mode(monkeypatch):
    from backend.agent_runtime import summarizer
    monkeypatch.setattr(cache_mode, "resolve_cache_mode", lambda agent, *a, **k: "original")
    assert summarizer._batch_size({"summarize_batch": 20}) == 0
    assert "_late" not in summarizer.summary_message({"summary": "x"}, {"summarize_batch": 20})
    monkeypatch.setattr(cache_mode, "resolve_cache_mode", lambda agent, *a, **k: "cache_optimized")
    assert summarizer._batch_size({"summarize_batch": 20}) == 20
    assert summarizer._batch_size({"summarize_batch": 0}) > 0
    assert summarizer.summary_message({"summary": "x"}, {})["_late"] is True
