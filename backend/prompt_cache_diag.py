"""Explain prompt-cache misses for every provider.

Prompt caches (Anthropic, OpenAI, DeepSeek, GLM, Gemini, OpenCode) reuse the
longest unchanged *prefix* of a request: tools, then the system prompt, then the
messages in order. Anything that changes earlier in the request makes the rest
uncacheable. This module remembers, per conversation, a chain hash of each part
of the previous request and reports the first part that differs, so the log
says *why* a call missed instead of only *that* it missed.

Best-effort and in memory: a restart loses the comparison for the next call,
and nothing here may ever break an LLM call.
"""

import hashlib
import json
import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

_logger = logging.getLogger(__name__)

_LIMIT = 256
_lock = threading.Lock()
_conversations: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def _digest(value: Any) -> str:
    raw = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _first_line(content: Any) -> str:
    if isinstance(content, list):
        content = next((p.get("text", "") for p in content
                        if isinstance(p, dict) and p.get("type") == "text"), "")
    text = str(content or "").strip()
    return text.splitlines()[0][:60] if text else ""


def _parts(payload: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """The request as an ordered list of (label, value), in cache-prefix order."""
    parts: List[Tuple[str, Any]] = [("tools", payload.get("tools") or [])]
    if payload.get("system") is not None:  # Anthropic-style top-level system
        parts.append(("system", payload["system"]))
    for index, message in enumerate(payload.get("messages") or []):
        role = message.get("role", "?")
        if role == "system" and index == 0:
            label = "system"
        else:
            label = f"message {index} ({role}: {_first_line(message.get('content'))!r})"
        parts.append((label, message))
    return parts


def _chain(parts: List[Tuple[str, Any]]) -> List[str]:
    hashes, previous = [], ""
    for _, value in parts:
        previous = _digest(previous + _digest(value))
        hashes.append(previous)
    return hashes


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _delta(old: str, new: str, width: int = 80) -> str:
    """TEMP diag: snippet around the first differing character."""
    i, limit = 0, min(len(old), len(new))
    while i < limit and old[i] == new[i]:
        i += 1
    start = max(0, i - 40)
    return "at=%d len %d->%d old=%r new=%r" % (i, len(old), len(new), old[start:i + width], new[start:i + width])


def conversation_key(model: str, payload: Dict[str, Any]) -> str:
    from backend.llm_usage_events import current_usage_context

    ctx = current_usage_context()
    if ctx.get("session_id") or ctx.get("agent_id"):
        return "|".join(str(ctx.get(k) or "") for k in ("source", "agent_id", "session_id")) + "|" + model
    messages = payload.get("messages") or []
    head = payload.get("system") or (messages[0] if messages else None)
    return "anon|" + _digest([model, head])[:12]


def diagnose(key: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Compare this request with the previous one of the same conversation."""
    parts = _parts(payload)
    hashes = _chain(parts)
    texts = [_text(value) for _, value in parts]
    with _lock:
        previous = _conversations.get(key)
        _conversations[key] = {"hashes": hashes, "labels": [label for label, _ in parts], "texts": texts}
        _conversations.move_to_end(key)
        while len(_conversations) > _LIMIT:
            _conversations.popitem(last=False)

    if previous is None:
        return {"reasons": ["first_call"], "reused_parts": 0, "previous_parts": 0, "changed": None}
    old = previous["hashes"]
    reused = 0
    while reused < min(len(old), len(hashes)) and old[reused] == hashes[reused]:
        reused += 1
    reasons: List[str] = []
    changed = None
    delta = None
    if reused < len(old):
        changed = parts[reused][0] if reused < len(parts) else previous["labels"][reused]
        if reused == 0:
            reasons.append("tools_changed")
        elif changed == "system":
            reasons.append("system_prompt_changed")
        else:
            reasons.append("history_rewritten")
        old_texts = previous.get("texts") or []
        if reused < len(parts) and reused < len(old_texts):
            delta = _delta(old_texts[reused], texts[reused])
    return {"reasons": reasons, "reused_parts": reused, "previous_parts": len(old), "changed": changed,
            "delta": delta}


def observe(provider: Optional[str], model: Optional[str], payload: Dict[str, Any],
            prompt_tokens: int = 0, cached_tokens: int = 0,
            cache_write_tokens: int = 0) -> Optional[Dict[str, Any]]:
    """Diagnose one finished call and log it. Never raises."""
    try:
        model = model or "?"
        key = conversation_key(model, payload)
        result = diagnose(key, payload)
        result.update(prompt_tokens=int(prompt_tokens or 0), cached_tokens=int(cached_tokens or 0),
                      cache_write_tokens=int(cache_write_tokens or 0))
        hit = (100 * result["cached_tokens"] // result["prompt_tokens"]) if result["prompt_tokens"] else 0
        line = ("prompt cache %s %s: prompt=%d cached=%d (%d%%) write=%d reused_parts=%d/%d reasons=%s%s"
                % (provider or "?", key, result["prompt_tokens"], result["cached_tokens"], hit,
                   result["cache_write_tokens"], result["reused_parts"], result["previous_parts"],
                   ",".join(result["reasons"]) or "-",
                   f" changed={result['changed']}" if result["changed"] else "")
                + (f" delta={result['delta']}" if result.get("delta") else ""))
        # A follow-up call whose prefix changed is the case worth seeing.
        if result["reasons"] and result["reasons"] != ["first_call"]:
            _logger.warning(line)
        else:
            _logger.info(line)
        return result
    except Exception as exc:  # diagnostics must never break the LLM path
        _logger.debug("prompt cache diagnosis failed: %s", exc)
        return None


def reset() -> None:
    """Forget every conversation (tests)."""
    with _lock:
        _conversations.clear()
