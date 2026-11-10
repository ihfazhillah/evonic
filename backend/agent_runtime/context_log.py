"""Append-only placement for context that changes during a turn.

Agent State and loaded skill instructions used to be rewritten in place near
the top of the message list on every LLM iteration. Any change there made the
provider's prompt cache miss for everything after it - usually the whole
history. ``ContextLog`` instead appends a section the first time it is sent
and again only when its text changes, after the newest message. Earlier
copies are never edited, so the prefix stays byte-identical and cacheable.
"""

from typing import Any, Dict, List, Optional

UPDATE_HEADER = ("[context update] Each section below replaces the earlier "
                 "version of the same section.")


class ContextLog:
    """Tracks which context sections a turn has sent, and their last text."""

    def __init__(self) -> None:
        self._sent: Dict[str, str] = {}

    def sync(self, messages: List[Dict[str, Any]], sections: Dict[str, Optional[str]],
             removed_text: Optional[Dict[str, str]] = None) -> bool:
        """Append a system message for sections that are new or changed.

        ``sections`` maps a key to its current text; ``None`` (or a missing
        key that was sent before) means the section is no longer active, and
        ``removed_text`` gives the line to send for it. Returns True when a
        message was appended.
        """
        changed: List[str] = []
        current = {key: text for key, text in sections.items() if text}
        for key, text in current.items():
            if self._sent.get(key) != text:
                changed.append(text)
        for key in list(self._sent):
            if key not in current:
                changed.append((removed_text or {}).get(key) or f"{key}: (no longer active)")
        if not changed:
            return False
        is_update = bool(self._sent)
        self._sent = dict(current)
        body = "\n\n".join(changed)
        messages.append({"role": "system",
                         "content": f"{UPDATE_HEADER}\n\n{body}" if is_update else body})
        return True
