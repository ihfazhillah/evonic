import pytest

from backend.agent_runtime import frozen_prompt as fp

PROMPT = ("You are Ghazal.\n\n"
          "## Knowledge Base\nfiles: a.md\n\n"
          "## Memory\nkeys: x\n\n"
          "## Rules\n" + "Follow the rules carefully. " * 40)


@pytest.fixture(autouse=True)
def _fresh():
    fp.reset()
    yield
    fp.reset()


def test_first_turn_sends_the_prompt_as_is():
    assert fp.freeze("a|s1", PROMPT) == (PROMPT, None, False)


def test_changed_section_becomes_an_update_and_the_prompt_stays_frozen():
    fp.freeze("a|s1", PROMPT)
    changed = PROMPT.replace("files: a.md", "files: a.md, b.md")
    sent, note, refreshed = fp.freeze("a|s1", changed)
    assert sent == PROMPT and not refreshed
    assert note == f"{fp.UPDATE_HEADER}\n\n## Knowledge Base\nfiles: a.md, b.md"
    # Same change on the next turn: same note, prompt still frozen.
    assert fp.freeze("a|s1", changed) == (PROMPT, note, False)


def test_removed_section_is_reported():
    fp.freeze("a|s1", PROMPT)
    _, note, _ = fp.freeze("a|s1", PROMPT.replace("## Memory\nkeys: x\n\n", ""))
    assert "## Memory\n(removed from your instructions)" in note


def test_large_change_refreshes_the_frozen_prompt():
    fp.freeze("a|s1", PROMPT)
    rewritten = PROMPT.replace("Follow the rules carefully. " * 40, "New rules. " * 60)
    sent, note, refreshed = fp.freeze("a|s1", rewritten)
    assert (sent, note, refreshed) == (rewritten, None, True)
    assert fp.freeze("a|s1", rewritten) == (rewritten, None, False)


def test_sessions_are_independent():
    fp.freeze("a|s1", PROMPT)
    other = PROMPT.replace("Ghazal", "Boss")
    assert fp.freeze("a|s2", other) == (other, None, False)


def test_headings_inside_code_fences_do_not_split_sections():
    prompt = "Intro\n\n## Tools\n```\n# not a heading\n```\nend"
    assert [k for k, _ in fp.sections(prompt)] == ["(preamble)", "## Tools"]
