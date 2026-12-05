import pytest

from skills.contextual_matching import EvidenceClassification, RequirementAssessment
from skills.extract import SkillEvidence
from skills.explainable_scoring import calculate_explainable_score
from skills.semantic_matching import SemanticAssessment, SemanticClassification
from skills.text_segments import TextSpan


def _contextual(
    skill_id: str,
    classification: EvidenceClassification,
) -> RequirementAssessment:
    alias = skill_id.title()
    evidence = (
        (
            SkillEvidence(
                skill_id=skill_id,
                matched_alias=alias,
                start=len("Used "),
                end=len("Used ") + len(alias),
                sentence=f"Used {alias} in a project.",
                section="Projects",
            ),
        )
        if classification is not EvidenceClassification.MISSING
        else ()
    )
    return RequirementAssessment(
        required_skill_id=skill_id,
        classification=classification,
        evidence=evidence,
        supporting_skill_id=skill_id if evidence else None,
        reason_code=f"{classification.value}_reason",
    )


def _semantic(
    skill_id: str,
    classification: SemanticClassification | None,
    *,
    similarity: float,
    evidence: TextSpan | None = None,
) -> SemanticAssessment:
    requirement_text = f"Requirement for {skill_id}"
    evidence_text = f"Built a service with {skill_id}."
    return SemanticAssessment(
        requirement=TextSpan(
            id=f"{skill_id}-requirement",
            text=requirement_text,
            start=0,
            end=len(requirement_text),
        ),
        classification=classification,
        evidence=evidence
        or TextSpan(
            id=f"{skill_id}-evidence",
            text=evidence_text,
            start=20,
            end=20 + len(evidence_text),
        ),
        similarity=similarity,
        reason_code="semantic_similarity_with_practical_evidence"
        if classification is SemanticClassification.SEMANTIC
        else "below_similarity_threshold",
    )


def test_score_counts_unique_supported_requirements_without_double_counting():
    result = calculate_explainable_score(
        [
            _contextual("python", EvidenceClassification.DIRECT),
            _contextual("sql", EvidenceClassification.RELATED),
            _contextual("machine-learning", EvidenceClassification.MISSING),
            _contextual("docker", EvidenceClassification.WEAK),
        ],
        {
            "python": [_semantic("python", SemanticClassification.SEMANTIC, similarity=0.99)],
            "sql": [_semantic("sql", SemanticClassification.SEMANTIC, similarity=0.99)],
            "machine-learning": [
                _semantic("machine-learning", SemanticClassification.SEMANTIC, similarity=0.8)
            ],
            "docker": [_semantic("docker", None, similarity=0.99)],
        },
    )

    assert result.score == 75
    assert result.supported_requirements == 3
    assert result.total_requirements == 4
    by_skill = {item.skill_id: item for item in result.requirements}
    assert by_skill["python"].support_source == "contextual"
    assert by_skill["python"].classification == "direct"
    assert by_skill["python"].evidence[0].evidence_id == "contextual:python:5:11"
    assert by_skill["sql"].support_source == "contextual"
    assert by_skill["sql"].classification == "related"
    assert by_skill["machine-learning"].support_source == "semantic"
    assert by_skill["machine-learning"].classification == "semantic"
    assert by_skill["machine-learning"].evidence[0].evidence_id == (
        "machine-learning-evidence"
    )
    assert by_skill["machine-learning"].evidence[0].start == 20
    assert by_skill["docker"].support_source is None
    assert by_skill["docker"].classification == "weak"


def test_score_is_zero_when_there_are_no_requirements():
    result = calculate_explainable_score([])

    assert result.score == 0
    assert result.supported_requirements == 0
    assert result.total_requirements == 0
    assert result.requirements == ()


def test_duplicate_or_unknown_requirements_are_rejected():
    direct = _contextual("python", EvidenceClassification.DIRECT)

    with pytest.raises(ValueError, match="unique skill requirements"):
        calculate_explainable_score([direct, direct])

    with pytest.raises(ValueError, match="unknown skill requirements"):
        calculate_explainable_score(
            [direct],
            {"sql": [_semantic("sql", SemanticClassification.SEMANTIC, similarity=0.8)]},
        )


def test_reused_semantic_evidence_counts_unique_requirements_and_keeps_offsets():
    shared_evidence = TextSpan(
        id="shared-evidence",
        text="Built a data pipeline using Python and SQL.",
        start=40,
        end=40 + len("Built a data pipeline using Python and SQL."),
    )
    python_match = _semantic(
        "python",
        SemanticClassification.SEMANTIC,
        similarity=0.9,
        evidence=shared_evidence,
    )
    sql_match = _semantic(
        "sql",
        SemanticClassification.SEMANTIC,
        similarity=0.9,
        evidence=shared_evidence,
    )

    result = calculate_explainable_score(
        [
            _contextual("python", EvidenceClassification.MISSING),
            _contextual("sql", EvidenceClassification.MISSING),
        ],
        {
            "python": [python_match, python_match],
            "sql": [sql_match],
        },
    )

    assert result.supported_requirements == 2
    assert result.total_requirements == 2
    assert result.score == 100
    for requirement in result.requirements:
        evidence = requirement.evidence[0]
        assert evidence.text == shared_evidence.text
        assert evidence.start == shared_evidence.start
        assert evidence.end == shared_evidence.end
