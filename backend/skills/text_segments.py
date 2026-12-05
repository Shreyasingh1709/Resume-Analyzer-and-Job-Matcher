"""Offset-preserving sentence and clause segmentation for semantic matching."""

from dataclasses import dataclass
import re


_SENTENCE_BREAK = re.compile(r"[.!?]+(?=\s|$)|\r\n|[\r\n]")
_CLAUSE_BREAK = re.compile(
    r";|:|,\s*(?:but|although|whereas)\b|\b(?:but|although|whereas|however)\b",
    re.IGNORECASE,
)
_MARKDOWN_HEADING = re.compile(r"^\s*#{1,6}\s*")

_SECTION_HEADINGS = {
    "summary": "Summary",
    "professional summary": "Summary",
    "summary / professional summary": "Summary",
    "skills": "Skills",
    "technical skills": "Skills",
    "skills / technical skills": "Skills",
    "projects": "Projects",
    "academic projects": "Projects",
    "projects / academic projects": "Projects",
    "experience": "Experience",
    "work experience": "Experience",
    "internships": "Experience",
    "education": "Education",
    "certifications": "Certifications",
}


@dataclass(frozen=True)
class TextSpan:
    id: str
    text: str
    start: int
    end: int
    section: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Text span id must not be empty")
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("Text span text must not be empty")
        if (
            not isinstance(self.start, int)
            or not isinstance(self.end, int)
            or self.start < 0
            or self.end <= self.start
        ):
            raise ValueError("Text span must contain non-empty text and valid offsets")
        if self.end - self.start != len(self.text):
            raise ValueError("Text span offsets must match its text length")


def extract_requirement_sentences(job_description: str) -> list[TextSpan]:
    """Return non-heading requirement sentences, preserving their source offsets."""
    return _split_sentences(job_description, "requirement")


def extract_evidence_clauses(resume_text: str) -> list[TextSpan]:
    """Return non-heading resume clauses, preserving offsets and section labels."""
    sentences = _split_sentences(resume_text, "evidence")
    sections = _section_updates(resume_text)
    clauses: list[TextSpan] = []
    for sentence in sentences:
        for start, end in _split_range(sentence.text, _CLAUSE_BREAK):
            clause_text = sentence.text[start:end]
            trimmed_start, trimmed_end = _trim_bounds(clause_text)
            if trimmed_start == trimmed_end:
                continue
            absolute_start = sentence.start + start + trimmed_start
            absolute_end = sentence.start + start + trimmed_end
            clauses.append(
                TextSpan(
                    id=f"evidence-{absolute_start}-{absolute_end}",
                    text=resume_text[absolute_start:absolute_end],
                    start=absolute_start,
                    end=absolute_end,
                    section=_section_for_offset(absolute_start, sections),
                )
            )
    return clauses


def split_sentences(text: str) -> list[TextSpan]:
    """Return non-empty sentences with section headings excluded."""
    return _split_sentences(text, "sentence")


def split_clauses(sentence: TextSpan) -> list[TextSpan]:
    """Split a sentence span into clauses while retaining absolute offsets."""
    clauses: list[TextSpan] = []
    for start, end in _split_range(sentence.text, _CLAUSE_BREAK):
        segment = sentence.text[start:end]
        trimmed_start, trimmed_end = _trim_bounds(segment)
        if trimmed_start == trimmed_end:
            continue
        absolute_start = sentence.start + start + trimmed_start
        absolute_end = sentence.start + start + trimmed_end
        clauses.append(
            TextSpan(
                id=f"{sentence.id}-clause-{absolute_start}-{absolute_end}",
                text=sentence.text[start + trimmed_start:start + trimmed_end],
                start=absolute_start,
                end=absolute_end,
                section=sentence.section,
            )
        )
    return clauses


def _split_sentences(text: str, prefix: str) -> list[TextSpan]:
    if not text:
        return []

    sections = _section_updates(text)
    result: list[TextSpan] = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(text):
        end = match.end()
        trimmed_start, trimmed_end = _trim_bounds(text[start:end])
        if trimmed_start < trimmed_end:
            absolute_start = start + trimmed_start
            absolute_end = start + trimmed_end
            segment = text[absolute_start:absolute_end]
            if not _is_section_heading(segment):
                result.append(
                    TextSpan(
                        id=f"{prefix}-{absolute_start}-{absolute_end}",
                        text=segment,
                        start=absolute_start,
                        end=absolute_end,
                        section=_section_for_offset(absolute_start, sections),
                    )
                )
        start = end

    trimmed_start, trimmed_end = _trim_bounds(text[start:])
    if trimmed_start < trimmed_end:
        absolute_start = start + trimmed_start
        absolute_end = start + trimmed_end
        segment = text[absolute_start:absolute_end]
        if not _is_section_heading(segment):
            result.append(
                TextSpan(
                    id=f"{prefix}-{absolute_start}-{absolute_end}",
                    text=segment,
                    start=absolute_start,
                    end=absolute_end,
                    section=_section_for_offset(absolute_start, sections),
                )
            )
    return result


def _split_range(text: str, boundary: re.Pattern[str]) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for match in boundary.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return spans


def _trim_bounds(text: str) -> tuple[int, int]:
    leading = len(text) - len(text.lstrip())
    return leading, len(text.rstrip())


def _is_section_heading(text: str) -> bool:
    raw = text.strip()
    markdown_heading = _MARKDOWN_HEADING.match(raw) is not None
    candidate = _MARKDOWN_HEADING.sub("", raw, count=1).strip()
    candidate = candidate.strip("*").strip()
    normalized = re.sub(r"\s+", " ", candidate.strip(" \t-*_|:")).casefold()
    return normalized in _SECTION_HEADINGS or markdown_heading or candidate.endswith(":")


def _section_updates(text: str) -> list[tuple[int, str | None]]:
    updates: list[tuple[int, str | None]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        candidate = line.rstrip("\r\n").strip()
        markdown_heading = _MARKDOWN_HEADING.match(candidate) is not None
        candidate = _MARKDOWN_HEADING.sub("", candidate, count=1).strip()
        candidate = candidate.strip("*").strip()
        normalized = re.sub(r"\s+", " ", candidate.strip(" \t-*_|:")).casefold()
        if normalized in _SECTION_HEADINGS:
            updates.append((offset + len(line), _SECTION_HEADINGS[normalized]))
        elif markdown_heading or candidate.endswith(":"):
            updates.append((offset + len(line), None))
        offset += len(line)
    return updates


def _section_for_offset(index: int, updates: list[tuple[int, str | None]]) -> str | None:
    section = None
    for offset, updated_section in updates:
        if index < offset:
            break
        section = updated_section
    return section
