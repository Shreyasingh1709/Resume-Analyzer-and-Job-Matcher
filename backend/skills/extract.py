import re

from skills.taxonomy import ALIAS_TO_ID, PROGRAMMING_LANGUAGE_IDS, SKILL_BY_ID

_SENTENCE_BREAK = re.compile(r"[.!?]+(?:\s+|$)|\r\n|[\r\n]")
_WORD = re.compile(r"[a-z0-9]+")
_BARE_C = re.compile(r"(?<![a-z0-9])c(?![a-z0-9+#])")
_BARE_R = re.compile(r"(?<![a-z0-9])r(?![a-z0-9])")

# These neighbors are ordinary English around the letter C, not the language.
_C_PREVIOUS_DENY = frozenset({"vitamin", "grade", "tier"})
_C_NEXT_DENY = frozenset({"drive", "section", "corp", "corporation", "suite", "grade", "level"})

_COMPILED_ALIASES = tuple(
    (
        re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"),
        skill_id,
        len(alias),
    )
    for alias, skill_id in sorted(ALIAS_TO_ID.items(), key=lambda item: len(item[0]), reverse=True)
)


def display_name(skill_id: str) -> str:
    return SKILL_BY_ID[skill_id].name


def names_for(skill_ids: set[str]) -> list[str]:
    return [
        display_name(skill_id)
        for skill_id in sorted(skill_ids, key=lambda skill_id: display_name(skill_id).casefold())
    ]


def extract_skill_ids(text: str) -> set[str]:
    if not text:
        return set()
    lowered = text.casefold()
    spans: list[tuple[int, int, str]] = []
    found: set[str] = set()

    matches: list[tuple[int, int, str, int]] = []
    for pattern, skill_id, length in _COMPILED_ALIASES:
        for match in pattern.finditer(lowered):
            matches.append((match.start(), match.end(), skill_id, length))
    matches.sort(key=lambda item: (-item[3], item[0]))

    for start, end, skill_id, _length in matches:
        if _overlaps(start, end, spans):
            continue
        spans.append((start, end, skill_id))
        found.add(skill_id)

    _add_bare_languages(lowered, spans, found)
    return found


def extract_skill_names(text: str) -> list[str]:
    return names_for(extract_skill_ids(text))


def _overlaps(start: int, end: int, spans: list[tuple[int, int, str]]) -> bool:
    return any(start < span_end and span_start < end for span_start, span_end, _skill_id in spans)


def _add_bare_languages(text: str, spans: list[tuple[int, int, str]], found: set[str]) -> None:
    sentences = _sentence_spans(text)
    for pattern, skill_id in ((_BARE_C, "c"), (_BARE_R, "r")):
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            if _overlaps(start, end, spans):
                continue
            if skill_id == "c" and _c_neighbor_rejected(text, start, end):
                continue
            sentence_start, sentence_end = _sentence_containing(start, sentences)
            if not _companion_in_sentence(sentence_start, sentence_end, spans, skill_id):
                continue
            spans.append((start, end, skill_id))
            found.add(skill_id)


def _c_neighbor_rejected(text: str, start: int, end: int) -> bool:
    previous = _previous_word(text, start)
    following = _next_word(text, end)
    return previous in _C_PREVIOUS_DENY or following in _C_NEXT_DENY


def _previous_word(text: str, start: int) -> str:
    words = list(_WORD.finditer(text, 0, start))
    if not words:
        return ""
    return words[-1].group(0)


def _next_word(text: str, end: int) -> str:
    match = _WORD.search(text, end)
    if match is None:
        return ""
    return match.group(0)


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(text):
        spans.append((start, match.end()))
        start = match.end()
    if start < len(text) or not spans:
        spans.append((start, len(text)))
    return spans


def _sentence_containing(index: int, sentences: list[tuple[int, int]]) -> tuple[int, int]:
    for start, end in sentences:
        if start <= index < end:
            return start, end
    return sentences[-1]


def _companion_in_sentence(
    sentence_start: int,
    sentence_end: int,
    spans: list[tuple[int, int, str]],
    bare_skill_id: str,
) -> bool:
    """True when this sentence, not the rest of the document, names another language."""
    for start, _end, skill_id in spans:
        if skill_id == bare_skill_id or skill_id not in PROGRAMMING_LANGUAGE_IDS:
            continue
        if sentence_start <= start < sentence_end:
            return True
    return False
