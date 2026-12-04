from dataclasses import dataclass
from enum import Enum
import re
from typing import Collection, Iterable

from skills.extract import SkillEvidence
from skills.taxonomy import RELATIONSHIPS, SKILL_BY_ID

RELATED_SUPPORT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset()

_ACTION_VERB = re.compile(
    r"\b(?:"
    r"analy[sz](?:e|ed|es|ing)|"
    r"automate[ds]?|"
    r"build|built|"
    r"configure[ds]?|"
    r"create[ds]?|"
    r"design(?:ed|s|ing)?|"
    r"develop(?:ed|s|ing)?|"
    r"deploy(?:ed|s|ing)?|"
    r"implement(?:ed|s|ing)?|"
    r"integrate[ds]?|"
    r"maintain(?:ed|s|ing)?|"
    r"optimi[sz](?:e|ed|es|ing)|"
    r"process(?:ed|es|ing)?|"
    r"quer(?:y|ied|ies|ying)|"
    r"test(?:ed|s|ing)?|"
    r"train(?:ed|s|ing)?|"
    r"use|used|uses|"
    r"write|wrote|written"
    r")\b",
    re.IGNORECASE,
)
_USAGE_LINK = re.compile(r"\b(?:in|using|with|via|through)\s+$", re.IGNORECASE)
_PASSIVE_USE_PREFIX = re.compile(
    r"^\s+(?:(?:was|were|is|are)\s+|(?:has|have)\s+been\s+|"
    r"will\s+be\s+|(?:is|are)\s+planned\s+to\s+be\s+)used\s+to\s+",
    re.IGNORECASE,
)
_NON_PRACTICAL_TAIL = re.compile(
    r"\b(?:know|knows|knew|familiar\s+with|interested\s+in|learning|learned|learnt|studying)\s*$",
    re.IGNORECASE,
)
_NON_PRACTICAL_USE_TAIL = re.compile(
    r"\b(?:know|knows|knew|learning|learned|learnt)\s+"
    r"(?:(?:how\s+)?to\s+)?use\s*$",
    re.IGNORECASE,
)
_FUTURE_INTENTION_PREFIX = re.compile(
    r"\b(?:will|shall)(?:\s+\w+){0,2}\s*$|"
    r"\b(?:plan(?:s|ned)?|want(?:s|ed)?|intend(?:s|ed)?|aim(?:s|ed)?|hope(?:s|d)?)"
    r"\s+to(?:\s+\w+)?\s*$|"
    r"\bwould\s+like\s+to(?:\s+\w+)?\s*$|"
    r"\b(?:am|is|are)\s+going\s+to\s*$",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(
    r";|:|,\s*(?:but|although|whereas)\b|\b(?:but|although|whereas|however)\b",
    re.IGNORECASE,
)
_ARTIFACT_NOUN = frozenset({
    "analysis",
    "app",
    "application",
    "classifier",
    "dashboard",
    "dataset",
    "experiment",
    "feature",
    "model",
    "models",
    "pipeline",
    "pipelines",
    "query",
    "queries",
    "report",
    "script",
    "service",
    "system",
    "tool",
    "workflow",
})


class EvidenceClassification(str, Enum):
    DIRECT = "direct"
    RELATED = "related"
    WEAK = "weak"
    MISSING = "missing"


@dataclass(frozen=True)
class RequirementAssessment:
    required_skill_id: str
    classification: EvidenceClassification
    evidence: tuple[SkillEvidence, ...]
    supporting_skill_id: str | None
    reason_code: str


def assess_requirements(
    required_skill_ids: Iterable[str],
    resume_evidence: Iterable[SkillEvidence],
    resume_text: str,
    *,
    support_allowlist: Collection[tuple[str, str]] | None = None,
) -> list[RequirementAssessment]:
    requirements = sorted(set(required_skill_ids))
    unknown_requirements = set(requirements) - set(SKILL_BY_ID)
    if unknown_requirements:
        raise ValueError(f"Unknown required skill ids: {sorted(unknown_requirements)}")

    related_pairs = {
        (relationship.source_id, relationship.target_id)
        for relationship in RELATIONSHIPS
        if relationship.kind == "related"
    }
    approved_pairs = frozenset(
        RELATED_SUPPORT_ALLOWLIST if support_allowlist is None else support_allowlist
    )
    invalid_pairs = approved_pairs - related_pairs
    if invalid_pairs:
        raise ValueError(f"Support allowlist contains unknown relationships: {sorted(invalid_pairs)}")

    evidence_by_skill: dict[str, list[SkillEvidence]] = {}
    practical_evidence: set[SkillEvidence] = set()
    for evidence in sorted(resume_evidence, key=lambda item: (item.start, item.end, item.skill_id)):
        if evidence.skill_id not in SKILL_BY_ID:
            raise ValueError(f"Unknown evidence skill id: {evidence.skill_id}")
        clause = _clause_for_evidence(evidence, resume_text)
        evidence_by_skill.setdefault(evidence.skill_id, []).append(evidence)
        if _has_practical_use(clause):
            practical_evidence.add(evidence)

    assessments = []
    for required_skill_id in requirements:
        direct_mentions = evidence_by_skill.get(required_skill_id, [])
        direct_evidence = [
            item for item in direct_mentions if item in practical_evidence
        ]
        if direct_evidence:
            reason_code = (
                "direct_practical_use_in_project_or_experience"
                if any(item.section in {"Projects", "Experience"} for item in direct_evidence)
                else "direct_practical_use_in_context"
            )
            assessments.append(
                RequirementAssessment(
                    required_skill_id=required_skill_id,
                    classification=EvidenceClassification.DIRECT,
                    evidence=tuple(direct_evidence),
                    supporting_skill_id=required_skill_id,
                    reason_code=reason_code,
                )
            )
            continue

        related_source_ids = sorted(
            source_id
            for source_id, target_id in approved_pairs
            if target_id == required_skill_id
            and any(
                item in practical_evidence
                for item in evidence_by_skill.get(source_id, [])
            )
        )
        if related_source_ids:
            supporting_skill_id = related_source_ids[0]
            related_evidence = tuple(
                item
                for item in evidence_by_skill[supporting_skill_id]
                if item in practical_evidence
            )
            assessments.append(
                RequirementAssessment(
                    required_skill_id=required_skill_id,
                    classification=EvidenceClassification.RELATED,
                    evidence=related_evidence,
                    supporting_skill_id=supporting_skill_id,
                    reason_code="approved_directional_related_practical_use",
                )
            )
            continue

        if direct_mentions:
            assessments.append(
                RequirementAssessment(
                    required_skill_id=required_skill_id,
                    classification=EvidenceClassification.WEAK,
                    evidence=tuple(direct_mentions),
                    supporting_skill_id=None,
                    reason_code="exact_skill_mentioned_without_practical_context",
                )
            )
            continue

        assessments.append(
            RequirementAssessment(
                required_skill_id=required_skill_id,
                classification=EvidenceClassification.MISSING,
                evidence=(),
                supporting_skill_id=None,
                reason_code="no_direct_or_approved_related_evidence",
            )
        )

    return assessments


def _clause_for_evidence(evidence: SkillEvidence, resume_text: str) -> tuple[str, int, int]:
    if (
        evidence.start < 0
        or evidence.end <= evidence.start
        or evidence.end > len(resume_text)
        or resume_text[evidence.start:evidence.end] != evidence.matched_alias
    ):
        raise ValueError("Skill evidence offsets do not match the resume text")

    relative_start = _locate_mention_in_sentence(evidence, resume_text)
    relative_end = relative_start + len(evidence.matched_alias)
    clause_start = 0
    clause_end = len(evidence.sentence)

    for boundary in _CLAUSE_BREAK.finditer(evidence.sentence):
        if boundary.end() <= relative_start:
            clause_start = boundary.end()
        elif boundary.start() >= relative_end:
            clause_end = boundary.start()
            break

    clause = evidence.sentence[clause_start:clause_end]
    return clause, relative_start - clause_start, relative_end - clause_start


def _locate_mention_in_sentence(evidence: SkillEvidence, resume_text: str) -> int:
    sentence = evidence.sentence
    alias = evidence.matched_alias
    search_start = 0
    while True:
        relative_start = sentence.find(alias, search_start)
        if relative_start < 0:
            break
        sentence_start = evidence.start - relative_start
        if (
            sentence_start >= 0
            and resume_text[sentence_start:sentence_start + len(sentence)] == sentence
        ):
            return relative_start
        search_start = relative_start + 1
    raise ValueError("Skill evidence mention is not present at its recorded sentence offset")


def _has_practical_use(clause: tuple[str, int, int]) -> bool:
    text, mention_start, mention_end = clause
    before_mention = text[:mention_start]
    if _NON_PRACTICAL_TAIL.search(before_mention):
        return False

    if _NON_PRACTICAL_USE_TAIL.search(before_mention):
        return False

    action_matches = list(_ACTION_VERB.finditer(before_mention))
    usage_link = _USAGE_LINK.search(before_mention)
    if usage_link:
        action_before_link = before_mention[:usage_link.start()]
        actions_before_link = list(_ACTION_VERB.finditer(action_before_link))
        if not actions_before_link:
            return False
        last_action_before_link = actions_before_link[-1]
        return bool(
            not _is_future_intention(action_before_link, last_action_before_link)
            and _contains_artifact(action_before_link)
        )

    after_mention = text[mention_end:]
    passive_use = _PASSIVE_USE_PREFIX.match(after_mention)
    if passive_use:
        passive_use_actions = list(
            _ACTION_VERB.finditer(after_mention[:passive_use.end()])
        )
        if passive_use_actions and _is_future_intention(
            after_mention,
            passive_use_actions[-1],
        ):
            return False

        passive_action = _ACTION_VERB.match(after_mention[passive_use.end():])
        if passive_action:
            return _contains_artifact(
                after_mention[passive_use.end() + passive_action.end():]
            )

    if not action_matches:
        return False

    last_action = action_matches[-1]
    if _is_future_intention(before_mention, last_action):
        return False

    gap = before_mention[last_action.end():]
    gap_words = re.findall(r"[a-z0-9]+", gap, re.IGNORECASE)
    if len(gap_words) > 1:
        return False

    if last_action.group(0).casefold() in {"use", "used", "uses"}:
        return True

    following_words = re.findall(r"[a-z0-9]+", after_mention, re.IGNORECASE)[:4]
    return any(word.casefold() in _ARTIFACT_NOUN for word in following_words)


def _is_future_intention(text: str, action: re.Match[str]) -> bool:
    return bool(_FUTURE_INTENTION_PREFIX.search(text[:action.start()]))


def _contains_artifact(text: str) -> bool:
    return any(
        word.casefold() in _ARTIFACT_NOUN
        for word in re.findall(r"[a-z0-9]+", text, re.IGNORECASE)
    )
