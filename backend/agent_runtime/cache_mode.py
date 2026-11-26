"""Per-model prompt cache mode.

Each model row carries ``prompt_cache_mode``:

- ``original`` (default): upstream Evonic behaviour, suited to local models
  with a limited context window (context rewritten in place, prompt rebuilt
  every turn, summary folded every turn, no message stamps).
- ``cache_optimized``: append-only context, frozen system prompt, stable tool
  list, batched summaries, sticky compaction and user message stamps, so
  providers with a prompt cache can reuse the history.

The mode follows the model actually in use: a session model override wins,
then a persisted fallback model, then the agent's model, then the default.
"""

import json
import logging
from typing import Any, Dict, Optional

ORIGINAL = "original"
CACHE_OPTIMIZED = "cache_optimized"
MODES = (ORIGINAL, CACHE_OPTIMIZED)

_logger = logging.getLogger(__name__)


def normalize(value: Any) -> str:
    return value if value in MODES else ORIGINAL


def mode_of(model: Optional[Dict[str, Any]]) -> str:
    return normalize((model or {}).get("prompt_cache_mode"))


def is_optimized(model: Optional[Dict[str, Any]]) -> bool:
    return mode_of(model) == CACHE_OPTIMIZED


def _enabled(model: Optional[Dict[str, Any]]) -> bool:
    return bool(model) and bool(model.get("enabled", True))


def active_model(agent: Optional[Dict[str, Any]], session_id: Optional[str] = None,
                 db=None) -> Optional[Dict[str, Any]]:
    """The model a turn would use, without probing the primary model."""
    if db is None:
        from models.db import db
    agent = agent or {}
    agent_id = agent.get("id") or agent.get("agent_id")
    try:
        if session_id and agent_id:
            raw = db.get_session_state(session_id, agent_id=agent_id)
            data = json.loads(raw) if raw else {}
            ov_id = data.get("model_override_id") if isinstance(data, dict) else None
            if ov_id:
                model = db.get_model_by_id(ov_id)
                if _enabled(model):
                    return model
        if agent_id:
            raw = db.get_agent_state(agent_id)
            state = json.loads(raw) if raw else {}
            fb_id = state.get("active_fallback_model_id") if isinstance(state, dict) else None
            if fb_id:
                model = db.get_model_by_id(fb_id)
                if _enabled(model):
                    return model
        model_id = agent.get("model_id")
        model = db.get_model_by_id(model_id) if model_id else None
        if model:
            return model
        return db.get_agent_model(agent_id) if agent_id else db.get_default_model()
    except Exception as e:
        _logger.warning("cache mode: failed to resolve active model for %s: %s", agent_id, e)
        return None


def resolve_cache_mode(agent: Optional[Dict[str, Any]], session_id: Optional[str] = None,
                       model: Optional[Dict[str, Any]] = None, db=None) -> str:
    """Mode of ``model`` when given, else of the agent's active model."""
    if model is None:
        model = active_model(agent, session_id, db=db)
    return mode_of(model)
