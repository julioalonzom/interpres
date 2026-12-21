"""Concise, versioned system/user prompts for scholastic Latin-to-English translation.

Two explicit output modes:
- ``markdown`` (Vetera Novis house style): preserves Markdown emphasis, inline
  footnotes (``^[...]``) in exact sequence, 1:1 block structure, and printed
  citation numerals, without bracketed Latin glosses.
- ``plain`` (general text-to-text): clean plain prose with no Markdown markup,
  footnotes, or bracketed Latin glosses.
"""

from __future__ import annotations

MODES = ("markdown", "plain")

SYSTEM_MARKDOWN = (
    "Translate the following scholastic Latin passage into faithful, scholarly English. "
    "Preserve the Markdown formatting, paragraph structure, inline footnotes (^[...]), "
    "and printed citation numerals exactly. Translate all embedded Latin quotations. "
    "Do not add bracketed Latin glosses. Output only the English translation."
)

SYSTEM_PLAIN = (
    "Translate the following scholastic Latin passage into faithful, scholarly English "
    "plain text without Markdown markup, footnotes, or bracketed Latin glosses. "
    "Translate all embedded Latin quotations and preserve printed citation numerals. "
    "Output only the English translation."
)


MAX_PREV_CHARS = 600


def _clip_prev(prev_la: str, max_chars: int = MAX_PREV_CHARS) -> str:
    s = prev_la.strip()
    if len(s) <= max_chars:
        return s
    # Keep the trailing tail (nearest to the target paragraph), snapped to a word boundary
    tail = s[-max_chars:]
    space = tail.find(" ")
    if space > 0:
        tail = tail[space + 1 :]
    return "... " + tail.strip()


def system_prompt(
    mode: str = "markdown",
    *,
    work_hint: str | None = None,
    prev_la: str | None = None,
) -> str:
    """Build system prompt with optional read-only work/context metadata.

    Keeping work metadata and preceding Latin context in the system message (rather
    than the user message) prevents smaller zero-shot models from echoing headers or
    translating the context block, while keeping the user turn strictly the single
    Latin paragraph to translate.
    """
    if mode == "markdown":
        base = SYSTEM_MARKDOWN
    elif mode == "plain":
        base = SYSTEM_PLAIN
    else:
        raise ValueError(f"Unknown translation mode: {mode!r} (expected one of {MODES})")

    extras: list[str] = []
    if work_hint:
        extras.append(f"Work: {work_hint}")
    if prev_la and prev_la.strip():
        extras.append(
            "Preceding Latin paragraph (read-only context — do not translate or repeat):\n"
            + _clip_prev(prev_la)
        )
    if not extras:
        return base
    return base + "\n\n" + "\n\n".join(extras)


def user_prompt(source_la: str) -> str:
    """Return strictly the target Latin paragraph to translate."""
    return source_la.strip()


def build_messages(
    source_la: str,
    prev_la: str | None = None,
    *,
    mode: str = "markdown",
    work_hint: str | None = None,
    target_en: str | None = None,
) -> list[dict[str, str]]:
    msgs = [
        {"role": "system", "content": system_prompt(mode, work_hint=work_hint, prev_la=prev_la)},
        {"role": "user", "content": user_prompt(source_la)},
    ]
    if target_en is not None:
        msgs.append({"role": "assistant", "content": target_en.strip()})
    return msgs
