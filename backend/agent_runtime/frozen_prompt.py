"""Keep each session's system prompt byte-stable for the prompt cache.

``build_system_prompt`` output changes during a session (KB files, memory keys,
the agent roster, an edited SYSTEM.md). The system prompt sits at the start of
every request, so any byte changed there makes every provider re-read the
whole conversation without the cache.

Per session, the first prompt is frozen and sent as-is on later turns. Sections
(split at ``#``/``##`` headings outside code fences) that changed since then go
out as one instructions-update note after the newest message. When the updates
grow past ``MAX_OVERRIDE_SHARE`` of the frozen prompt, the frozen copy is
replaced by the current prompt (one full cache miss) instead of growing further.

In memory: a restart starts every session from its current prompt.
"""

import re
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

MAX_OVERRIDE_SHARE = 0.3
UPDATE_HEADER = ("[instructions update] Each section below replaces the section with "
                 "the same heading in your system instructions.")

_LIMIT = 512
_SECTION_HEADING = re.compile(r"^#{1,2} \S")
_PREAMBLE = "(preamble)"

_lock = threading.Lock()
_frozen: "OrderedDict[str, str]" = OrderedDict()


def sections(prompt: str) -> List[Tuple[str, str]]:
    """Split a prompt into ``(heading, text)`` at ``#``/``##`` headings outside code fences."""
    found: List[Tuple[str, str]] = []
    heading, lines, fenced = _PREAMBLE, [], False
    for line in prompt.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not fenced and _SECTION_HEADING.match(line):
            found.append((heading, "\n".join(lines)))
            heading, lines = line.strip(), []
        lines.append(line)
    found.append((heading, "\n".join(lines)))
    unique: List[Tuple[str, str]] = []
    seen: Dict[str, int] = {}
    for key, text in found:
        seen[key] = seen.get(key, 0) + 1
        unique.append((key if seen[key] == 1 else f"{key} #{seen[key]}", text.strip("\n")))
    return unique


def instruction_updates(frozen: str, prompt: str) -> Tuple[List[str], int]:
    """Texts of the sections of ``prompt`` that differ from ``frozen``, and their size."""
    old = dict(sections(frozen))
    new = sections(prompt)
    updates: List[str] = []
    for key, text in new:
        if old.get(key) == text:
            continue
        if key == _PREAMBLE:
            updates.append("[updated opening of your instructions]\n" + text)
        elif text:
            updates.append(text)
    names = {key for key, _ in new}
    for key in old:
        if key not in names:
            updates.append(f"{key}\n(removed from your instructions)")
    return updates, sum(len(text) for text in updates)


def freeze(key: str, prompt: str) -> Tuple[str, Optional[str], bool]:
    """Return ``(system_prompt_to_send, update_note_or_None, refreshed)`` for a session."""
    with _lock:
        frozen = _frozen.get(key)
        refreshed = False
        note = None
        if frozen is None:
            frozen = prompt
        elif frozen != prompt:
            updates, size = instruction_updates(frozen, prompt)
            if size > MAX_OVERRIDE_SHARE * len(frozen):
                frozen, refreshed = prompt, True
            elif updates:
                note = UPDATE_HEADER + "\n\n" + "\n\n".join(updates)
        _frozen[key] = frozen
        _frozen.move_to_end(key)
        while len(_frozen) > _LIMIT:
            _frozen.popitem(last=False)
        return frozen, note, refreshed


def forget(key: str) -> None:
    """Drop a session's frozen prompt (e.g. after /clear)."""
    with _lock:
        _frozen.pop(key, None)


def reset() -> None:
    with _lock:
        _frozen.clear()
