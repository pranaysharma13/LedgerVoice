"""Turn a reply written for the screen into text for speech (M2, D73).

The engine asks the model for plain spoken sentences when a message was spoken; this
is the backstop for whatever formatting still comes back: markdown emphasis, code
marks, headings, list bullets and links are removed, and line breaks become sentence
breaks. Words and numbers are never changed, so the read-back's amount and account
digits reach the speaker exactly as the code wrote them.
"""

from __future__ import annotations

import re

_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
# a mark must not touch a letter or digit outside it, so snake_case stays whole
_EMPHASIS = re.compile(r"(?<![\w*_`])(\*\*|__|\*|_|`)(?=\S)(.+?)(?<=\S)\1(?![\w*_`])")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.MULTILINE)
_SPACES = re.compile(r"[ \t]+")


def for_speech(text: str) -> str:
    out = _LINK.sub(r"\1", text)
    for _ in range(2):  # nested emphasis, e.g. **_word_**
        out = _EMPHASIS.sub(r"\2", out)
    out = _HEADING.sub("", out)
    out = _BULLET.sub("", out)
    lines = [_SPACES.sub(" ", line).strip() for line in out.splitlines()]
    sentences: list[str] = []
    for line in lines:
        if not line:
            continue
        if sentences and not sentences[-1].endswith((".", "!", "?", ":", ",")):
            sentences[-1] += "."
        sentences.append(line)
    return " ".join(sentences)
