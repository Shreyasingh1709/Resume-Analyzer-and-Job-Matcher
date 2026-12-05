from dataclasses import dataclass
from typing import Mapping, Sequence

from skills.contextual_matching import (
    EvidenceClassification,
    RequirementAssessment,
)
from skills.extract import SkillEvidence
from skills.semantic_matching import SemanticAssessment, SemanticClassification
from skills.text_segments import TextSpan


@dataclass(frozen=True)
class EvidenceReference:
    text: str
    start: int
    end: int
    context: str
    source: str
    skill_id: str | None
    section: str | None
    evidence_id: str | None = None


@dataclass(frozen=True)
class RequirementScore:
    skill_id: str
    classification: str
    support_source: str | None
    reason_code: str
    evidence: tuple[EvidenceReference, ...]
    semantic_similarity: float | None


@dataclass(frozen=True)
class ExplainableScore:
    score: int
    supported_requirements: int
    total_requirements: int
    requirements: tuple[RequirementScore, ...]


def calculate_explainable_score(
    contextual_assessments: Sequence[RequirementAssessment],
    semantic_assessments_by_skill: Mapping[str, Sequence[SemanticAssessment]] | None = None,
) -> ExplainableScore:
    semantic_by_skill = semantic_assessments_by_skill or {}
    skill_ids = [item.required_skill_id for item in contextual_assessments]
    if len(skill_ids) != len(set(skill_ids)):
        raise ValueError("Contextual assessments must contain unique skill requirements")
    unknown_semantic_skills = set(semantic_by_skill) - set(skill_ids)
    if unknown_semantic_skills:
        raise ValueError(
            "Semantic assessments reference unknown skill requirements: "
            f"{sorted(unknown_semantic_skills)}"
        )

    scored_requirements = []
    for assessment in contextual_assessments:
        if assessment.classification in {
            EvidenceClassification.DIRECT,
            EvidenceClassification.RELATED,
        }:
            scored_requirements.append(
                RequirementScore(
                    skill_id=assessment.required_skill_id,
                    classification=assessment.classification.value,
                    support_source="contextual",
                    reason_code=assessment.reason_code,
                    evidence=tuple(
                        _contextual_reference(item) for item in assessment.evidence
                    ),
                    semantic_similarity=None,
                )
            )
            continue

        semantic_match = _best_semantic_match(
            semantic_by_skill.get(assessment.required_skill_id, ())
        )
        if semantic_match is not None:
            if semantic_match.evidence is None or semantic_match.similarity is None:
                raise ValueError("Semantic matches must include evidence and similarity")
            scored_requirements.append(
                RequirementScore(
                    skill_id=assessment.required_skill_id,
                    classification=SemanticClassification.SEMANTIC.value,
                    support_source="semantic",
                    reason_code=semantic_match.reason_code,
                    evidence=(_semantic_reference(semantic_match.evidence),),
                    semantic_similarity=semantic_match.similarity,
                )
            )
            continue

        scored_requirements.append(
            RequirementScore(
                skill_id=assessment.required_skill_id,
                classification=assessment.classification.value,
                support_source=None,
                reason_code=assessment.reason_code,
                evidence=tuple(
                    _contextual_reference(item) for item in assessment.evidence
                ),
                semantic_similarity=None,
            )
        )

    supported_count = sum(
        requirement.support_source is not None for requirement in scored_requirements
    )
    total = len(scored_requirements)
    score = int(supported_count / total * 100) if total else 0
    return ExplainableScore(
        score=score,
        supported_requirements=supported_count,
        total_requirements=total,
        requirements=tuple(scored_requirements),
    )


def _best_semantic_match(
    assessments: Sequence[SemanticAssessment],
) -> SemanticAssessment | None:
    matches = [
        assessment
        for assessment in assessments
        if assessment.classification is SemanticClassification.SEMANTIC
    ]
    if not matches:
        return None
    if any(item.evidence is None or item.similarity is None for item in matches):
        raise ValueError("Semantic matches must include evidence and similarity")
    return min(
        matches,
        key=lambda item: (
            -item.similarity,
            item.requirement.start,
            item.requirement.id,
        ),
    )


def _contextual_reference(evidence: SkillEvidence) -> EvidenceReference:
    return EvidenceReference(
        text=evidence.matched_alias,
        start=evidence.start,
        end=evidence.end,
        context=evidence.sentence,
        source="contextual",
        skill_id=evidence.skill_id,
        section=evidence.section,
        evidence_id=(
            f"contextual:{evidence.skill_id}:{evidence.start}:{evidence.end}"
        ),
    )


def _semantic_reference(evidence: TextSpan) -> EvidenceReference:
    return EvidenceReference(
        text=evidence.text,
        start=evidence.start,
        end=evidence.end,
        context=evidence.text,
        source="semantic",
        skill_id=None,
        section=None,
        evidence_id=evidence.id,
    )
