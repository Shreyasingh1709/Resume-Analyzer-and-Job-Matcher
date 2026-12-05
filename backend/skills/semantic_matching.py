"""Standalone, contextual-gated semantic matching and evaluation utilities."""

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import re
import threading
from typing import Protocol, Sequence

from skills.text_segments import TextSpan, extract_evidence_clauses

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQUENCE_TOKENS = 256
WINDOW_OVERLAP_TOKENS = 32

_ACTION = re.compile(
    r"\b(?:analy[sz](?:e|ed|es|ing)|automat(?:e|ed|es|ing)|build(?:s|ing)?|built|"
    r"configur(?:e|ed|es|ing)|creat(?:e|ed|es|ing)|design(?:ed|s|ing)?|"
    r"debug(?:ged|ging|s)?|develop(?:ed|s|ing)?|deploy(?:ed|s|ing)?|"
    r"implement(?:ed|s|ing)?|"
    r"execut(?:e|ed|es|ing)|integrat(?:e|ed|es|ing)|"
    r"maintain(?:ed|s|ing)?|optimi[sz](?:e|ed|es|ing)|"
    r"process(?:ed|es|ing)?|quer(?:y|ied|ies|ying)|"
    r"ran|run(?:s|ning)?|test(?:ed|s|ing)?|"
    r"train(?:ed|s|ing)?|troubleshoot(?:ed|ing|s)?|troubleshot|"
    r"us(?:e|ed|es)|validat(?:e|ed|es|ing)|"
    r"verif(?:y|ied|ies|ying)|writes?|writing|wrote|written)\b",
    re.IGNORECASE,
)
_ARTIFACT = re.compile(
    r"\b(?:api|apis|application|applications|app|apps|authentication|"
    r"automation|backend|classifier|code|dashboard|dashboards|data|dataset|"
    r"database|databases|endpoint|endpoints|experiment|feature|features|"
    r"infrastructure|integration|microservices?|model|models|pipeline|pipelines|"
    r"query|queries|test[\s-]+plans?|"
    r"report|reports|script|scripts|security|service|services|software|system|"
    r"systems|tool|tools|workflow|workflows|website|websites)\b",
    re.IGNORECASE,
)
_PRACTICAL_ACTION = re.compile(
    r"\b(?:automat(?:e|ed|es|ing)|build(?:s|ing)?|built|"
    r"configur(?:e|ed|es|ing)|debug(?:ged|ging|s)?|"
    r"develop(?:ed|s|ing)?|deploy(?:ed|s|ing)?|"
    r"execut(?:e|ed|es|ing)|implement(?:ed|s|ing)?|integrat(?:e|ed|es|ing)|"
    r"maintain(?:ed|s|ing)?|optimi[sz](?:e|ed|es|ing)|"
    r"process(?:ed|es|ing)?|quer(?:y|ied|ies|ying)|ran|run(?:s|ning)?|"
    r"test(?:ed|s|ing)?|train(?:ed|s|ing)?|"
    r"troubleshoot(?:ed|ing|s)?|troubleshot|"
    r"validat(?:e|ed|es|ing)|verif(?:y|ied|ies|ying))\b",
    re.IGNORECASE,
)
_STRONG_PRACTICAL_ACTION = re.compile(
    r"\b(?:deploy(?:ed|s)?|maintain(?:ed|s)?|test(?:ed|ing)|"
    r"debug(?:ged|s)?|troubleshoot(?:ed|s)?|troubleshot|"
    r"validat(?:e|ed|es)|verif(?:y|ied|ies))\b",
    re.IGNORECASE,
)
_DISCUSSION_ACTION_PREFIX = re.compile(
    r"\b(?:discuss(?:ed|es|ing)|discussion|review(?:ed|s|ing)|"
    r"document(?:ed|ing|s)?)"
    r"(?:\s+(?:about|of|the|a|an|how|to)){0,2}\s*$",
    re.IGNORECASE,
)
_DOCUMENTATION_OR_PLANNING = re.compile(
    r"\b(?:document(?:ation|ed|ing|s)?|spec(?:ification)?s?|"
    r"discuss(?:ed|es|ing)|discussion|planned|planning|"
    r"review(?:ed|s|ing)|review)\b",
    re.IGNORECASE,
)
_TECHNICAL_PLAN = re.compile(
    r"\b(?:api|backend|deployment|implementation|migration|project|"
    r"release|software|test|testing)\s+plans?\b|"
    r"\bplans?\s+(?:for|to)\s+(?:the\s+)?"
    r"(?:api|backend|deployment|implementation|migration|project|"
    r"release|software|test|testing)\b",
    re.IGNORECASE,
)
_TEST_PLAN = re.compile(r"\btest[\s-]+plans?\b", re.IGNORECASE)
_DOCUMENTED_ARTIFACT = re.compile(
    r"\b(?:document(?:ed|ing)|documentation)\b"
    r"(?:\s+\w+){0,2}\s+"
    r"\b(?:api|endpoint|integration|model|pipeline|service|test|workflow)\b"
    r"(?:\s+\w+){0,2}",
    re.IGNORECASE,
)
_NON_PRACTICAL_ARTIFACT = re.compile(
    r"\b(?:api|backend|endpoint|service|software|system|test)\b"
    r"(?:\s+\w+){0,2}\s+"
    r"(?:design|spec(?:ification)?s?|plans?|documentation|documents?)\b",
    re.IGNORECASE,
)
_NEGATED_ACTION_PREFIX = re.compile(
    r"\b(?:without|never|cannot|can't|did\s+not|does\s+not|do\s+not|"
    r"failed\s+to|not)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)
_ONGOING_ACTION_PREFIX = re.compile(
    r"\b(?:currently|ongoing|in\s+progress|working\s+on)\b"
    r"(?:\s+\w+){0,3}\s*$|"
    r"\b(?:am|is|are)\s+"
    r"(?:(?:currently|actively|presently|now)\s+)?(?:being\s+)?$",
    re.IGNORECASE,
)
_NON_PRACTICAL = re.compile(
    r"\b(?:interested\s+in|interest\s+in|familiar\s+with)\b|"
    r"\b(?:expert|proficient|skilled|experienced)\s+(?:in|with|at)\b|"
    r"^\s*(?:i(?:\s+am|'m)\s+|i\s+)?(?:currently\s+)?"
    r"(?:learning|studying)\b|"
    r"\b(?:i\s+)?(?:know|knows|knew)\s+(?:how\s+to\s+)?",
    re.IGNORECASE,
)
_FUTURE_PREFIX = re.compile(
    r"\b(?:will|shall)\s+(?:(?:be|have)\s+)?(?:\w+\s+){0,2}$|"
    r"\b(?:plan(?:s|ned)?|want(?:s|ed)?|intend(?:s|ed)?|aim(?:s|ed)?|"
    r"hope(?:s|d)?)\s+to(?:\s+\w+){0,2}\s*$|"
    r"\bwould\s+like\s+to(?:\s+\w+){0,2}\s*$|"
    r"\b(?:am|is|are)\s+going\s+to\s+(?:be\s+)?(?:\w+\s+){0,2}$|"
    r"\b(?:is|are)\s+planned\s+to\s+be\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)


class SentenceEncoder(Protocol):
    """Embedding backend; implementations must window without truncating text."""

    def windows(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int,
    ) -> Sequence[str]:
        ...

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        ...


class SemanticClassification(str, Enum):
    SEMANTIC = "semantic"


@dataclass(frozen=True)
class SemanticCandidate:
    requirement: TextSpan
    evidence: TextSpan
    similarity: float | None
    context_eligible: bool
    reason_code: str | None


@dataclass(frozen=True)
class SemanticAssessment:
    requirement: TextSpan
    classification: SemanticClassification | None
    evidence: TextSpan | None
    similarity: float | None
    reason_code: str


@dataclass(frozen=True)
class RequirementGroundTruth:
    requirement_id: str
    supported: bool
    supporting_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class CandidatePairGroundTruth:
    requirement_id: str
    evidence_id: str
    relevant: bool


@dataclass(frozen=True)
class EvaluationMetrics:
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    evidence_selection_accuracy: float | None


@dataclass(frozen=True)
class ThresholdCalibration:
    selected_threshold: float
    selection_method: str
    threshold_values_evaluated: int
    calibration_requirement_metrics: EvaluationMetrics
    calibration_pair_metrics: EvaluationMetrics
    calibration_pair_metrics_without_context_gate: EvaluationMetrics


@dataclass(frozen=True)
class EvaluatedCandidate:
    split: str
    candidate: SemanticCandidate
    pair_relevant: bool
    predicted_without_context_gate: bool
    predicted_with_context_gate: bool


@dataclass(frozen=True)
class EvaluationReport:
    dataset_status: str
    review_status: str
    model_name: str
    model_revision: str | None
    max_sequence_tokens: int
    threshold_calibration: ThresholdCalibration | None
    held_out_requirement_metrics: EvaluationMetrics | None
    held_out_pair_metrics: EvaluationMetrics | None
    held_out_pair_metrics_without_context_gate: EvaluationMetrics | None
    evidence_selection_accuracy: float | None
    context_rejected_candidate_count: int
    context_gate_false_positives_prevented: int
    candidate_records: tuple[EvaluatedCandidate, ...]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        raise ValueError("Embedding vectors must be non-empty and have equal dimensions")
    if any(not math.isfinite(value) for value in left) or any(
        not math.isfinite(value) for value in right
    ):
        raise ValueError("Embedding vectors must contain only finite values")
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Embedding vectors must have non-zero magnitude")
    return dot_product / (left_norm * right_norm)


def score_candidates(
    requirements: Sequence[TextSpan],
    evidence_clauses: Sequence[TextSpan],
    *,
    encoder: SentenceEncoder | None = None,
    evaluation_mode: bool = False,
    candidate_pairs: Sequence[tuple[str, str]] | None = None,
) -> list[SemanticCandidate]:
    """Score requirement/evidence pairs, retaining context-rejected candidates."""
    _validate_spans(requirements, "requirement")
    _validate_spans(evidence_clauses, "evidence")
    requirement_by_id = {span.id: span for span in requirements}
    evidence_by_id = {span.id: span for span in evidence_clauses}
    pairs = (
        [(requirement.id, evidence.id) for requirement in requirements for evidence in evidence_clauses]
        if candidate_pairs is None
        else list(candidate_pairs)
    )
    if any(
        not isinstance(pair, tuple)
        or len(pair) != 2
        or any(not isinstance(span_id, str) for span_id in pair)
        for pair in pairs
    ):
        raise ValueError("Candidate pairs must contain requirement/evidence id tuples")
    if len(set(pairs)) != len(pairs):
        raise ValueError("Candidate pairs must be unique")
    for requirement_id, evidence_id in pairs:
        if requirement_id not in requirement_by_id or evidence_id not in evidence_by_id:
            raise ValueError("Candidate pair references an unknown span id")

    ordered_pairs = sorted(
        pairs,
        key=lambda pair: (
            requirement_by_id[pair[0]].start,
            requirement_by_id[pair[0]].id,
            evidence_by_id[pair[1]].start,
            evidence_by_id[pair[1]].id,
        ),
    )
    eligibility = {
        pair: _context_rejection_reason(evidence_by_id[pair[1]].text)
        for pair in ordered_pairs
    }
    to_embed = [
        pair
        for pair in ordered_pairs
        if eligibility[pair] is None
        or evaluation_mode
        or eligibility[pair] in {
            "insufficient_practical_evidence",
            "ongoing_or_in_progress_action",
        }
    ]
    similarities: dict[tuple[str, str], float] = {}
    if to_embed:
        selected_encoder = encoder or _load_sentence_encoder()
        text_by_reference = {
            ("requirement", span.id): span.text for span in requirements
        }
        text_by_reference.update({
            ("evidence", span.id): span.text for span in evidence_clauses
        })
        embedding_by_text = _encode_unique_texts(
            [
                text_by_reference[(kind, span_id)]
                for pair in to_embed
                for kind, span_id in zip(("requirement", "evidence"), pair)
            ],
            selected_encoder,
        )
        for requirement_id, evidence_id in to_embed:
            similarities[(requirement_id, evidence_id)] = _span_similarity(
                text_by_reference[("requirement", requirement_id)],
                text_by_reference[("evidence", evidence_id)],
                embedding_by_text,
            )

    return [
        SemanticCandidate(
            requirement=requirement_by_id[requirement_id],
            evidence=evidence_by_id[evidence_id],
            similarity=similarities.get((requirement_id, evidence_id)),
            context_eligible=eligibility[(requirement_id, evidence_id)] is None,
            reason_code=eligibility[(requirement_id, evidence_id)],
        )
        for requirement_id, evidence_id in ordered_pairs
    ]


def select_semantic_assessments(
    requirements: Sequence[TextSpan],
    candidates: Sequence[SemanticCandidate],
    *,
    threshold: float,
) -> list[SemanticAssessment]:
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    _validate_spans(requirements, "requirement")
    candidate_by_requirement: dict[str, list[SemanticCandidate]] = {}
    known_requirements = {span.id: span for span in requirements}
    for candidate in candidates:
        if candidate.requirement.id not in known_requirements:
            raise ValueError("Candidate references an unknown requirement")
        if candidate.similarity is not None and not math.isfinite(candidate.similarity):
            raise ValueError("Candidate similarity must be finite")
        candidate_by_requirement.setdefault(candidate.requirement.id, []).append(candidate)

    assessments = []
    for requirement in sorted(requirements, key=lambda span: (span.start, span.id)):
        related = candidate_by_requirement.get(requirement.id, [])
        eligible = [
            item
            for item in related
            if item.context_eligible
            and item.similarity is not None
            and _has_sufficient_practical_evidence(item.evidence.text)
        ]
        if not eligible:
            insufficient_evidence = any(
                item.reason_code == "insufficient_practical_evidence"
                or (
                    item.context_eligible
                    and not _has_sufficient_practical_evidence(item.evidence.text)
                )
                for item in related
            )
            ongoing_evidence = any(
                item.reason_code == "ongoing_or_in_progress_action"
                for item in related
            )
            assessments.append(
                SemanticAssessment(
                    requirement=requirement,
                    classification=None,
                    evidence=None,
                    similarity=None,
                    reason_code=(
                        "no_candidate_evidence"
                        if not related
                        else "insufficient_practical_evidence"
                        if insufficient_evidence
                        else "ongoing_or_in_progress_action"
                        if ongoing_evidence
                        else "no_context_eligible_evidence"
                    ),
                )
            )
            continue
        qualifying = [item for item in eligible if item.similarity >= threshold]
        best = _best_candidate(qualifying or eligible)
        if qualifying:
            assessments.append(
                SemanticAssessment(
                    requirement=requirement,
                    classification=SemanticClassification.SEMANTIC,
                    evidence=best.evidence,
                    similarity=best.similarity,
                    reason_code="semantic_similarity_with_practical_evidence",
                )
            )
        else:
            assessments.append(
                SemanticAssessment(
                    requirement=requirement,
                    classification=None,
                    evidence=best.evidence,
                    similarity=best.similarity,
                    reason_code="below_similarity_threshold",
                )
            )
    return assessments


def calibrate_threshold(
    candidates: Sequence[SemanticCandidate],
    requirement_labels: Sequence[RequirementGroundTruth],
    pair_labels: Sequence[CandidatePairGroundTruth],
) -> ThresholdCalibration:
    _validate_labels(candidates, requirement_labels, pair_labels)
    scores = sorted(
        {
            candidate.similarity
            for candidate in candidates
            if candidate.similarity is not None
            and candidate.context_eligible
            and _has_sufficient_practical_evidence(candidate.evidence.text)
        }
    )
    thresholds = scores or [0.0]
    best_threshold = thresholds[0]
    best_metrics: EvaluationMetrics | None = None
    for threshold in thresholds:
        requirement_metrics = _requirement_metrics(
            candidates, requirement_labels, threshold
        )
        if best_metrics is None or (
            requirement_metrics.f1,
            requirement_metrics.precision,
        ) > (best_metrics.f1, best_metrics.precision):
            best_threshold = threshold
            best_metrics = requirement_metrics
    if best_metrics is None:
        raise ValueError("Threshold calibration requires at least one threshold")
    pair_metrics = _pair_metrics(candidates, pair_labels, best_threshold, gated=True)
    ungated_pair_metrics = _pair_metrics(
        candidates, pair_labels, best_threshold, gated=False
    )
    return ThresholdCalibration(
        selected_threshold=best_threshold,
        selection_method="maximum_calibration_requirement_f1_then_precision",
        threshold_values_evaluated=len(thresholds),
        calibration_requirement_metrics=best_metrics,
        calibration_pair_metrics=pair_metrics,
        calibration_pair_metrics_without_context_gate=ungated_pair_metrics,
    )


def evaluate_dataset(
    dataset_path: Path,
    *,
    encoder: SentenceEncoder | None = None,
) -> EvaluationReport:
    dataset = _load_dataset(dataset_path)
    if dataset["review_status"] != "reviewed":
        raise ValueError("Evaluation and threshold calibration require reviewed labels")
    requirements, evidence, requirement_labels, pair_labels = _read_reviewed_records(dataset)
    _validate_split_assignments(dataset, requirements, evidence)
    candidates_by_split: dict[str, list[SemanticCandidate]] = {}
    for split in ("calibration", "held_out"):
        split_requirements = [item for item in requirements if _split_for_id(dataset, item.id) == split]
        split_evidence = [item for item in evidence if _split_for_id(dataset, item.id) == split]
        split_pairs = [
            (item["requirement_id"], item["evidence_id"])
            for item in dataset["candidate_pairs"]
            if item["split"] == split
        ]
        # Evaluation deliberately scores rejected candidates to measure the gate's
        # false-positive reduction; inference leaves those candidates unembedded.
        candidates = score_candidates(
            split_requirements,
            split_evidence,
            encoder=encoder,
            evaluation_mode=True,
            candidate_pairs=split_pairs,
        )
        candidates_by_split[split] = candidates

    calibration_requirement_labels = [
        item for item in requirement_labels
        if _split_for_id(dataset, item.requirement_id) == "calibration"
    ]
    calibration_candidate_keys = {
        (item.requirement.id, item.evidence.id)
        for item in candidates_by_split["calibration"]
    }
    calibration_pair_labels = [
        item for item in pair_labels
        if (item.requirement_id, item.evidence_id) in calibration_candidate_keys
    ]
    calibration = calibrate_threshold(
        candidates_by_split["calibration"],
        calibration_requirement_labels,
        calibration_pair_labels,
    )
    threshold = calibration.selected_threshold
    held_out_requirement_labels = [
        item for item in requirement_labels
        if _split_for_id(dataset, item.requirement_id) == "held_out"
    ]
    held_out_pair_labels = [
        item for item in pair_labels
        if _split_for_id(dataset, item.requirement_id) == "held_out"
    ]
    held_out_candidates = candidates_by_split["held_out"]
    held_out_requirements = [
        item for item in requirements if _split_for_id(dataset, item.id) == "held_out"
    ]
    held_out_requirement_metrics = _requirement_metrics(
        held_out_candidates, held_out_requirement_labels, threshold
    )
    held_out_pair_metrics = _pair_metrics(
        held_out_candidates, held_out_pair_labels, threshold, gated=True
    )
    held_out_ungated_metrics = _pair_metrics(
        held_out_candidates, held_out_pair_labels, threshold, gated=False
    )
    assessments = select_semantic_assessments(
        held_out_requirements, held_out_candidates, threshold=threshold
    )
    selection_accuracy = _evidence_selection_accuracy(
        assessments, held_out_requirement_labels
    )
    pair_truth = {
        (item.requirement_id, item.evidence_id): item.relevant
        for item in pair_labels
    }
    rejected = [
        candidate for candidate in held_out_candidates
        if not candidate.context_eligible
    ]
    prevented_false_positives = sum(
        candidate.similarity is not None
        and candidate.similarity >= threshold
        and _has_sufficient_practical_evidence(candidate.evidence.text)
        and not pair_truth[(candidate.requirement.id, candidate.evidence.id)]
        for candidate in rejected
    )
    evaluated_candidate_records = tuple(
        EvaluatedCandidate(
            split=split,
            candidate=candidate,
            pair_relevant=pair_truth[
                (candidate.requirement.id, candidate.evidence.id)
            ],
            predicted_without_context_gate=(
                candidate.similarity is not None
                and candidate.similarity >= threshold
                and _has_sufficient_practical_evidence(candidate.evidence.text)
            ),
            predicted_with_context_gate=(
                candidate.context_eligible
                and candidate.similarity is not None
                and candidate.similarity >= threshold
                and _has_sufficient_practical_evidence(candidate.evidence.text)
            ),
        )
        for split in ("calibration", "held_out")
        for candidate in candidates_by_split[split]
    )
    return EvaluationReport(
        dataset_status=dataset["dataset_status"],
        review_status=dataset["review_status"],
        model_name=dataset.get("model", {}).get("name", MODEL_NAME),
        model_revision=dataset.get("model", {}).get("revision"),
        max_sequence_tokens=MAX_SEQUENCE_TOKENS,
        threshold_calibration=calibration,
        held_out_requirement_metrics=held_out_requirement_metrics,
        held_out_pair_metrics=held_out_pair_metrics,
        held_out_pair_metrics_without_context_gate=held_out_ungated_metrics,
        evidence_selection_accuracy=selection_accuracy,
        context_rejected_candidate_count=len(rejected),
        context_gate_false_positives_prevented=prevented_false_positives,
        candidate_records=evaluated_candidate_records,
    )


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate semantic matching labels.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--validate-draft",
        action="store_true",
        help="Validate a pending-review dataset without embeddings or metrics.",
    )
    args = parser.parse_args(argv)
    dataset = _load_dataset(args.dataset)
    if args.validate_draft:
        print(
            f"Dataset schema is valid; review_status={dataset['review_status']}. "
            "No model evaluation or calibration was run."
        )
        return 0
    report = evaluate_dataset(args.dataset)
    print(json.dumps(_report_to_dict(report), indent=2, sort_keys=True))
    return 0


def _context_rejection_reason(text: str) -> str | None:
    if _NON_PRACTICAL.search(text):
        return "learning_or_familiarity_statement"
    actions = list(_ACTION.finditer(text))
    if not actions:
        if _has_documentation_or_planning(text):
            return "documentation_or_planning_only"
        return "no_practical_action"
    practical_action = False
    future_action = False
    ongoing_action = False
    for action in actions:
        if _is_test_plan_noun(text, action):
            continue
        if _FUTURE_PREFIX.search(text[:action.start()]):
            future_action = True
            continue
        if _ONGOING_ACTION_PREFIX.search(text[:action.start()]):
            ongoing_action = True
            continue
        if _action_is_negated(text, action):
            continue
        if (
            _is_practical_action(action)
            and _action_has_nearby_artifact_matching(
                text, action, include_test_plan=False
            )
        ):
            return None
        if _action_has_nearby_artifact(text, action):
            practical_action = True
    if _has_documentation_or_planning(text):
        return "documentation_or_planning_only"
    if practical_action:
        return "insufficient_practical_evidence"
    if future_action:
        return "future_or_planned_action"
    if ongoing_action:
        return "ongoing_or_in_progress_action"
    return "action_without_technical_artifact"


def _encode_unique_texts(
    texts: Sequence[str],
    encoder: SentenceEncoder,
) -> dict[str, tuple[tuple[float, ...], ...]]:
    windows_by_text = {}
    unique_windows = []
    seen_windows = set()
    for text in dict.fromkeys(texts):
        windows = tuple(
            encoder.windows(
                text,
                max_tokens=MAX_SEQUENCE_TOKENS,
                overlap_tokens=WINDOW_OVERLAP_TOKENS,
            )
        )
        if not windows or any(not item for item in windows):
            raise ValueError("Encoder must return non-empty text windows")
        windows_by_text[text] = windows
        for window in windows:
            if window not in seen_windows:
                unique_windows.append(window)
                seen_windows.add(window)

    raw_embeddings = encoder.encode(unique_windows)
    if len(raw_embeddings) != len(unique_windows):
        raise ValueError("Encoder returned an unexpected number of embeddings")
    embedding_by_window: dict[str, tuple[float, ...]] = {}
    for window, vector in zip(unique_windows, raw_embeddings):
        values = tuple(float(value) for value in vector)
        if not values or any(not math.isfinite(value) for value in values):
            raise ValueError("Encoder returned an invalid embedding")
        embedding_by_window[window] = values
    return {
        text: tuple(embedding_by_window[window] for window in windows)
        for text, windows in windows_by_text.items()
    }


def _action_has_nearby_artifact(text: str, action: re.Match[str]) -> bool:
    return _action_has_nearby_artifact_matching(
        text, action, include_test_plan=True
    )


def _action_has_nearby_artifact_matching(
    text: str,
    action: re.Match[str],
    *,
    include_test_plan: bool,
) -> bool:
    for clause in extract_evidence_clauses(text):
        if action.start() < clause.start or action.end() > clause.end:
            continue
        action_start = action.start() - clause.start
        action_end = action.end() - clause.start
        non_practical_artifact_spans = [
            match.span()
            for pattern in (
                _TEST_PLAN,
                _DOCUMENTED_ARTIFACT,
                _NON_PRACTICAL_ARTIFACT,
            )
            for match in pattern.finditer(clause.text)
        ]
        for artifact in _ARTIFACT.finditer(clause.text):
            if not include_test_plan and _TEST_PLAN.fullmatch(artifact.group()):
                continue
            if not include_test_plan and any(
                start <= artifact.start() and artifact.end() <= end
                for start, end in non_practical_artifact_spans
            ):
                continue
            if artifact.end() <= action_start:
                intervening = clause.text[artifact.end():action_start]
            elif artifact.start() >= action_end:
                intervening = clause.text[action_end:artifact.start()]
            else:
                return True
            if len(re.findall(r"\b\w+\b", intervening)) <= 8:
                return True
    return False


def _is_test_plan_noun(text: str, action: re.Match[str]) -> bool:
    return action.group().casefold() in {"test", "tests"} and (
        _TEST_PLAN.match(text, action.start()) is not None
    )


def _has_documentation_or_planning(text: str) -> bool:
    return any(
        _DOCUMENTATION_OR_PLANNING.search(clause.text)
        or _TECHNICAL_PLAN.search(clause.text)
        or _NON_PRACTICAL_ARTIFACT.search(clause.text)
        for clause in extract_evidence_clauses(text)
    )


def _action_is_negated(text: str, action: re.Match[str]) -> bool:
    return _NEGATED_ACTION_PREFIX.search(text[:action.start()]) is not None


def _action_is_ongoing(text: str, action: re.Match[str]) -> bool:
    return _ONGOING_ACTION_PREFIX.search(text[:action.start()]) is not None


def _is_practical_action(action: re.Match[str]) -> bool:
    return _PRACTICAL_ACTION.fullmatch(action.group()) is not None


def _has_sufficient_practical_evidence(text: str) -> bool:
    return _practical_evidence_strength(text) > 0


def _practical_evidence_strength(text: str) -> int:
    if _NON_PRACTICAL.search(text):
        return 0
    strongest_evidence = 0
    for clause in extract_evidence_clauses(text):
        for action in _PRACTICAL_ACTION.finditer(clause.text):
            if _is_test_plan_noun(clause.text, action):
                continue
            if _DISCUSSION_ACTION_PREFIX.search(clause.text[:action.start()]):
                continue
            if _FUTURE_PREFIX.search(clause.text[:action.start()]):
                continue
            if _action_is_ongoing(clause.text, action):
                continue
            if _action_is_negated(clause.text, action):
                continue
            if _action_has_nearby_artifact_matching(
                clause.text, action, include_test_plan=False
            ):
                if _STRONG_PRACTICAL_ACTION.fullmatch(action.group()):
                    return 2
                strongest_evidence = max(strongest_evidence, 1)
    return strongest_evidence


def _best_candidate(candidates: Sequence[SemanticCandidate]) -> SemanticCandidate:
    if not candidates or any(item.similarity is None for item in candidates):
        raise ValueError("Candidate ranking requires scored evidence")
    return min(
        candidates,
        key=lambda item: (
            -_practical_evidence_strength(item.evidence.text),
            -item.similarity,
            item.evidence.start,
            item.evidence.end,
            item.evidence.id,
        ),
    )


def _span_similarity(
    requirement_text: str,
    evidence_text: str,
    embedding_by_text: dict[str, tuple[tuple[float, ...], ...]],
) -> float:
    left = embedding_by_text.get(requirement_text)
    right = embedding_by_text.get(evidence_text)
    if left is None or right is None:
        raise ValueError("Missing embeddings for candidate span")
    return max(cosine_similarity(a, b) for a in left for b in right)


def _validate_spans(spans: Sequence[TextSpan], label: str) -> None:
    seen_ids = set()
    for span in spans:
        if not isinstance(span, TextSpan):
            raise TypeError(f"{label} inputs must be TextSpan instances")
        if span.id in seen_ids:
            raise ValueError(f"{label} span ids must be unique")
        seen_ids.add(span.id)


def _validate_labels(
    candidates: Sequence[SemanticCandidate],
    requirement_labels: Sequence[RequirementGroundTruth],
    pair_labels: Sequence[CandidatePairGroundTruth],
) -> None:
    requirement_ids = [item.requirement_id for item in requirement_labels]
    if any(not isinstance(item, str) or not item for item in requirement_ids):
        raise ValueError("Requirement label ids must be non-empty strings")
    if len(set(requirement_ids)) != len(requirement_ids):
        raise ValueError("Requirement labels must have unique ids")
    candidate_keys = [
        (item.requirement.id, item.evidence.id) for item in candidates
    ]
    candidate_ids = set(candidate_keys)
    if len(candidate_ids) != len(candidate_keys):
        raise ValueError("Scored candidate pairs must be unique")
    if any(
        item.similarity is None or not math.isfinite(item.similarity)
        for item in candidates
    ):
        raise ValueError("Evaluation requires a finite score for every candidate pair")
    pair_ids = [(item.requirement_id, item.evidence_id) for item in pair_labels]
    if any(not isinstance(item.relevant, bool) for item in pair_labels):
        raise ValueError("Candidate-pair relevance labels must be boolean")
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Candidate-pair labels must have unique pairs")
    if set(pair_ids) != candidate_ids:
        raise ValueError("Candidate-pair labels must cover every scored candidate exactly")
    candidate_requirement_ids = {item.requirement.id for item in candidates}
    if not candidate_requirement_ids.issubset(set(requirement_ids)):
        raise ValueError("Every candidate requirement must have a requirement label")
    pair_truth = {
        (item.requirement_id, item.evidence_id): item.relevant
        for item in pair_labels
    }
    for label in requirement_labels:
        if not isinstance(label.supported, bool):
            raise ValueError("Requirement support labels must be boolean")
        if len(set(label.supporting_evidence_ids)) != len(
            label.supporting_evidence_ids
        ):
            raise ValueError("Supporting evidence ids must be unique")
        if not label.supported and label.supporting_evidence_ids:
            raise ValueError("Unsupported requirements cannot list supporting evidence")
        if label.supported and not label.supporting_evidence_ids:
            raise ValueError("Supported requirements must list supporting evidence")
        for evidence_id in label.supporting_evidence_ids:
            if (label.requirement_id, evidence_id) not in candidate_ids:
                raise ValueError("Supporting evidence must be a candidate for its requirement")
            if not pair_truth[(label.requirement_id, evidence_id)]:
                raise ValueError("Supporting evidence must have a relevant pair label")
        relevant_evidence_ids = {
            evidence_id
            for requirement_id, evidence_id in pair_truth
            if requirement_id == label.requirement_id
            and pair_truth[(requirement_id, evidence_id)]
        }
        if relevant_evidence_ids != set(label.supporting_evidence_ids):
            raise ValueError(
                "Requirement support labels must agree with pair relevance labels"
            )


def _requirement_metrics(
    candidates: Sequence[SemanticCandidate],
    labels: Sequence[RequirementGroundTruth],
    threshold: float,
) -> EvaluationMetrics:
    best_score: dict[str, float] = {}
    eligible_by_requirement: dict[str, list[SemanticCandidate]] = {}
    for candidate in candidates:
        if (
            not candidate.context_eligible
            or candidate.similarity is None
            or not _has_sufficient_practical_evidence(candidate.evidence.text)
        ):
            continue
        requirement_id = candidate.requirement.id
        eligible_by_requirement.setdefault(requirement_id, []).append(candidate)
        best_score[requirement_id] = max(
            best_score.get(requirement_id, -math.inf), candidate.similarity
        )
    predicted = {
        label.requirement_id: best_score.get(label.requirement_id, -math.inf) >= threshold
        for label in labels
    }
    best_evidence = {}
    for requirement_id, eligible in eligible_by_requirement.items():
        qualifying = [
            item for item in eligible if item.similarity is not None
            and item.similarity >= threshold
        ]
        best_evidence[requirement_id] = _best_candidate(qualifying or eligible)
    truth = {label.requirement_id: label.supported for label in labels}
    counts = _confusion_counts(truth, predicted)
    accuracy = _evidence_selection_accuracy_from_map(best_evidence, labels, predicted)
    return _metrics(*counts, evidence_selection_accuracy=accuracy)


def _pair_metrics(
    candidates: Sequence[SemanticCandidate],
    labels: Sequence[CandidatePairGroundTruth],
    threshold: float,
    *,
    gated: bool,
) -> EvaluationMetrics:
    candidate_by_pair = {
        (item.requirement.id, item.evidence.id): item for item in candidates
    }
    truth = {(item.requirement_id, item.evidence_id): item.relevant for item in labels}
    if set(candidate_by_pair) != set(truth):
        raise ValueError("Pair labels must correspond exactly to scored candidates")
    predicted = {}
    for key, candidate in candidate_by_pair.items():
        predicted[key] = (
            candidate.similarity is not None
            and candidate.similarity >= threshold
            and _has_sufficient_practical_evidence(candidate.evidence.text)
            and (candidate.context_eligible or not gated)
        )
    return _metrics(*_confusion_counts(truth, predicted), evidence_selection_accuracy=None)


def _confusion_counts(
    truth: dict[object, bool],
    predicted: dict[object, bool],
) -> tuple[int, int, int, int]:
    tp = sum(truth[key] and predicted[key] for key in truth)
    fp = sum(not truth[key] and predicted[key] for key in truth)
    tn = sum(not truth[key] and not predicted[key] for key in truth)
    fn = sum(truth[key] and not predicted[key] for key in truth)
    return tp, fp, tn, fn


def _metrics(
    tp: int,
    fp: int,
    tn: int,
    fn: int,
    *,
    evidence_selection_accuracy: float | None,
) -> EvaluationMetrics:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    return EvaluationMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=false_positive_rate,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        evidence_selection_accuracy=evidence_selection_accuracy,
    )


def _evidence_selection_accuracy(
    assessments: Sequence[SemanticAssessment],
    labels: Sequence[RequirementGroundTruth],
) -> float | None:
    assessment_by_id = {item.requirement.id: item for item in assessments}
    supported = [item for item in labels if item.supported]
    if not supported:
        return None
    correct = sum(
        assessment_by_id.get(label.requirement_id) is not None
        and assessment_by_id[label.requirement_id].classification
        is SemanticClassification.SEMANTIC
        and assessment_by_id[label.requirement_id].evidence is not None
        and assessment_by_id[label.requirement_id].evidence.id
        in label.supporting_evidence_ids
        for label in supported
    )
    return correct / len(supported)


def _evidence_selection_accuracy_from_map(
    selected: dict[str, SemanticCandidate],
    labels: Sequence[RequirementGroundTruth],
    predicted: dict[str, bool],
) -> float | None:
    supported = [item for item in labels if item.supported]
    if not supported:
        return None
    correct = sum(
        label.requirement_id in selected
        and predicted.get(label.requirement_id, False)
        and selected[label.requirement_id].evidence.id in label.supporting_evidence_ids
        for label in supported
    )
    return correct / len(supported)


def _load_sentence_encoder() -> SentenceEncoder:
    return _SentenceTransformerEncoder.get()


class _SentenceTransformerEncoder:
    _instance: "_SentenceTransformerEncoder | None" = None
    _instance_lock = threading.Lock()

    @classmethod
    def get(cls) -> SentenceEncoder:
        instance = cls._instance
        if instance is not None:
            return instance
        with cls._instance_lock:
            instance = cls._instance
            if instance is None:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as error:
                    raise RuntimeError(
                        "Semantic evaluation requires sentence-transformers to be installed"
                    ) from error
                model = SentenceTransformer(MODEL_NAME, device="cpu")
                model.max_seq_length = MAX_SEQUENCE_TOKENS
                instance = cls(model)
                cls._instance = instance
        return instance

    def __init__(self, model: object) -> None:
        self._model = model
        self._tokenizer = model.tokenizer

    def windows(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int,
    ) -> Sequence[str]:
        if max_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError("Invalid token window configuration")
        encoded = self._tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            return_offsets_mapping=True,
        )
        offsets = [
            (int(start), int(end))
            for start, end in encoded["offset_mapping"]
            if end > start
        ]
        input_ids = encoded["input_ids"]
        if len(input_ids) <= max_tokens:
            return [text]
        if not offsets:
            raise ValueError("Tokenizer did not provide offsets for a long input")
        special_tokens = len(input_ids) - len(offsets)
        capacity = max_tokens - special_tokens
        if capacity <= 0:
            raise ValueError("Model special tokens exceed the maximum input length")
        overlap = min(overlap_tokens, capacity - 1)
        windows = []
        token_start = 0
        while token_start < len(offsets):
            token_end = min(token_start + capacity, len(offsets))
            while True:
                char_start = offsets[token_start][0]
                char_end = offsets[token_end - 1][1]
                window = text[char_start:char_end]
                tokenized_window = self._tokenizer(
                    window,
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
                if len(tokenized_window) <= max_tokens:
                    break
                token_end -= 1
                if token_end <= token_start:
                    raise ValueError("A token cannot fit within the model input limit")
            windows.append(window)
            if token_end == len(offsets):
                break
            token_start = max(token_start + 1, token_end - overlap)
        return windows

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return vectors.tolist()


def _load_dataset(dataset_path: Path) -> dict:
    with dataset_path.open("r", encoding="utf-8") as handle:
        dataset = json.load(handle)
    required_keys = {
        "schema_version",
        "dataset_id",
        "dataset_status",
        "review_status",
        "review",
        "model",
        "split_policy",
        "requirements",
        "evidence",
        "candidate_pairs",
    }
    if not isinstance(dataset, dict) or not required_keys.issubset(dataset):
        raise ValueError("Evaluation dataset is missing required schema fields")
    if dataset["schema_version"] != 1:
        raise ValueError("Unsupported evaluation dataset schema version")
    if not isinstance(dataset["dataset_id"], str) or not dataset["dataset_id"]:
        raise ValueError("dataset_id must be a non-empty string")
    if not isinstance(dataset["dataset_status"], str):
        raise ValueError("dataset_status must be a string")
    if dataset["review_status"] not in {"pending_human_review", "reviewed"}:
        raise ValueError("Invalid evaluation dataset review_status")
    if dataset["review_status"] == "pending_human_review" and not str(
        dataset["dataset_status"]
    ).startswith("draft_"):
        raise ValueError("Pending datasets must have a draft dataset_status")
    if dataset["review_status"] == "reviewed" and dataset["dataset_status"] != "reviewed":
        raise ValueError("Reviewed datasets must have dataset_status='reviewed'")
    review = dataset["review"]
    if not isinstance(review, dict) or not {"reviewer", "reviewed_at"}.issubset(review):
        raise ValueError("review must include reviewer and reviewed_at fields")
    if dataset["review_status"] == "pending_human_review":
        if review["reviewer"] is not None or review["reviewed_at"] is not None:
            raise ValueError("Pending datasets cannot contain completed review metadata")
    elif not all(
        isinstance(review[key], str) and review[key]
        for key in ("reviewer", "reviewed_at")
    ):
        raise ValueError("Reviewed datasets require reviewer and reviewed_at values")
    model_config = dataset.get("model")
    if not isinstance(model_config, dict) or model_config.get("name") != MODEL_NAME:
        raise ValueError(f"Evaluation model must be {MODEL_NAME}")
    if model_config.get("max_sequence_tokens") != MAX_SEQUENCE_TOKENS:
        raise ValueError("Dataset model token limit must match the configured limit")
    split_policy = dataset["split_policy"]
    if (
        not isinstance(split_policy, dict)
        or split_policy.get("name") != "concept_and_paraphrase_family_grouped"
        or set(split_policy.get("splits", [])) != {"calibration", "held_out"}
    ):
        raise ValueError("Dataset split_policy is invalid")
    _validate_dataset_records(dataset)
    return dataset


def _validate_dataset_records(dataset: dict) -> None:
    requirements = dataset["requirements"]
    evidence = dataset["evidence"]
    pairs = dataset["candidate_pairs"]
    if not all(isinstance(items, list) for items in (requirements, evidence, pairs)):
        raise ValueError("Requirements, evidence, and candidate_pairs must be lists")
    if not all(isinstance(item, dict) for item in requirements + evidence + pairs):
        raise ValueError("Dataset records must be JSON objects")
    requirement_ids = [item.get("requirement_id") for item in requirements]
    evidence_ids = [item.get("evidence_id") for item in evidence]
    if any(
        not isinstance(item, str) or not item
        for item in requirement_ids + evidence_ids
    ):
        raise ValueError("Dataset record ids must be non-empty strings")
    if len(set(requirement_ids)) != len(requirement_ids):
        raise ValueError("Requirement ids must be unique")
    if len(set(evidence_ids)) != len(evidence_ids):
        raise ValueError("Evidence ids must be unique")
    requirement_map = {item["requirement_id"]: item for item in requirements}
    evidence_map = {item["evidence_id"]: item for item in evidence}
    pair_keys = set()
    for requirement in requirements:
        for key in (
            "text",
            "concept_id",
            "paraphrase_family_id",
            "split",
            "candidate_evidence_ids",
            "proposed_labels",
        ):
            if key not in requirement:
                raise ValueError(f"Requirement record is missing {key}")
        if requirement["split"] not in {"calibration", "held_out"}:
            raise ValueError("Requirement split must be calibration or held_out")
        if not isinstance(requirement["candidate_evidence_ids"], list):
            raise ValueError("candidate_evidence_ids must be a list")
        if any(
            not isinstance(item, str) or not item
            for item in requirement["candidate_evidence_ids"]
        ):
            raise ValueError("candidate_evidence_ids must contain non-empty strings")
        if len(set(requirement["candidate_evidence_ids"])) != len(
            requirement["candidate_evidence_ids"]
        ):
            raise ValueError("candidate_evidence_ids must be unique")
        if dataset["review_status"] == "pending_human_review":
            labels = requirement["proposed_labels"]
        else:
            labels = requirement.get("reviewed_labels")
            if labels is None:
                raise ValueError("Reviewed datasets must contain reviewed_labels")
        _validate_requirement_label(requirement, labels)
    for item in evidence:
        for key in ("text", "split", "proposed_labels"):
            if key not in item:
                raise ValueError(f"Evidence record is missing {key}")
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError("Evidence text must not be empty")
        if not isinstance(item["proposed_labels"], dict):
            raise ValueError("Evidence proposed_labels must be an object")
        if item["split"] not in {"calibration", "held_out"}:
            raise ValueError("Evidence split must be calibration or held_out")
    evidence_text_split = {}
    for item in evidence:
        normalized_text = " ".join(item["text"].casefold().split())
        if (
            normalized_text in evidence_text_split
            and evidence_text_split[normalized_text] != item["split"]
        ):
            raise ValueError("Duplicate evidence text cannot cross evaluation splits")
        evidence_text_split[normalized_text] = item["split"]
    for pair in pairs:
        for key in ("requirement_id", "evidence_id", "split", "proposed_labels"):
            if key not in pair:
                raise ValueError(f"Candidate-pair record is missing {key}")
        requirement_id = pair["requirement_id"]
        evidence_id = pair["evidence_id"]
        if requirement_id not in requirement_map or evidence_id not in evidence_map:
            raise ValueError("Candidate pair references an unknown record")
        if pair["split"] != requirement_map[requirement_id]["split"]:
            raise ValueError("Candidate pair split must match its requirement")
        if pair["split"] != evidence_map[evidence_id]["split"]:
            raise ValueError("Evidence cannot cross calibration and held-out splits")
        if evidence_id not in requirement_map[requirement_id]["candidate_evidence_ids"]:
            raise ValueError("Candidate pair is absent from candidate_evidence_ids")
        key = (requirement_id, evidence_id)
        if key in pair_keys:
            raise ValueError("Candidate pair ids must be unique")
        pair_keys.add(key)
        labels_key = "proposed_labels" if dataset["review_status"] == "pending_human_review" else "reviewed_labels"
        if labels_key not in pair:
            raise ValueError("Candidate pair label record is missing")
        if not isinstance(pair[labels_key], dict) or not isinstance(
            pair[labels_key].get("relevant"), bool
        ):
            raise ValueError("Candidate pair relevance label must be boolean")
    expected_pairs = {
        (requirement["requirement_id"], evidence_id)
        for requirement in requirements
        for evidence_id in requirement["candidate_evidence_ids"]
    }
    if pair_keys != expected_pairs:
        raise ValueError("Candidate-pair records must cover candidate_evidence_ids exactly")
    for requirement in requirements:
        if not isinstance(requirement["text"], str) or not requirement["text"].strip():
            raise ValueError("Requirement text must not be empty")
        for evidence_id in requirement["candidate_evidence_ids"]:
            if evidence_id not in evidence_map:
                raise ValueError("Requirement references unknown evidence")
    _validate_group_splits(requirements)


def _validate_requirement_label(requirement: dict, labels: dict) -> None:
    if not isinstance(labels, dict) or not isinstance(labels.get("supported"), bool):
        raise ValueError("Requirement support label must be boolean")
    supporting = labels.get("supporting_evidence_ids")
    if not isinstance(supporting, list):
        raise ValueError("supporting_evidence_ids must be a list")
    if labels["supported"] != bool(supporting):
        raise ValueError("Support status and supporting evidence ids disagree")
    if not set(supporting).issubset(set(requirement["candidate_evidence_ids"])):
        raise ValueError("Supporting evidence must be a candidate for the requirement")


def _validate_group_splits(requirements: Sequence[dict]) -> None:
    for field in ("concept_id", "paraphrase_family_id"):
        split_by_group = {}
        for requirement in requirements:
            group = requirement[field]
            if not isinstance(group, str) or not group:
                raise ValueError(f"{field} must be a non-empty string")
            split = requirement["split"]
            if group in split_by_group and split_by_group[group] != split:
                raise ValueError(f"{field} leakage across evaluation splits")
            split_by_group[group] = split


def _validate_split_assignments(
    dataset: dict,
    requirements: Sequence[TextSpan],
    evidence: Sequence[TextSpan],
) -> None:
    _validate_group_splits(dataset["requirements"])
    requirement_splits = {
        item["requirement_id"]: item["split"] for item in dataset["requirements"]
    }
    evidence_splits = {item["evidence_id"]: item["split"] for item in dataset["evidence"]}
    if any(requirement_splits[item.id] not in {"calibration", "held_out"} for item in requirements):
        raise ValueError("Invalid requirement split")
    if any(evidence_splits[item.id] not in {"calibration", "held_out"} for item in evidence):
        raise ValueError("Invalid evidence split")


def _read_reviewed_records(
    dataset: dict,
) -> tuple[
    list[TextSpan],
    list[TextSpan],
    list[RequirementGroundTruth],
    list[CandidatePairGroundTruth],
]:
    requirements = [
        TextSpan(
            id=item["requirement_id"],
            text=item["text"],
            start=0,
            end=len(item["text"]),
        )
        for item in dataset["requirements"]
    ]
    evidence = [
        TextSpan(
            id=item["evidence_id"],
            text=item["text"],
            start=0,
            end=len(item["text"]),
            section=item.get("section"),
        )
        for item in dataset["evidence"]
    ]
    requirement_labels = [
        RequirementGroundTruth(
            requirement_id=item["requirement_id"],
            supported=item["reviewed_labels"]["supported"],
            supporting_evidence_ids=tuple(
                item["reviewed_labels"]["supporting_evidence_ids"]
            ),
        )
        for item in dataset["requirements"]
    ]
    pair_labels = [
        CandidatePairGroundTruth(
            requirement_id=item["requirement_id"],
            evidence_id=item["evidence_id"],
            relevant=item["reviewed_labels"]["relevant"],
        )
        for item in dataset["candidate_pairs"]
    ]
    return requirements, evidence, requirement_labels, pair_labels


def _split_for_id(dataset: dict, record_id: str) -> str:
    for field, key in (
        ("requirements", "requirement_id"),
        ("evidence", "evidence_id"),
    ):
        for record in dataset[field]:
            if record[key] == record_id:
                return record["split"]
    raise ValueError(f"Unknown dataset record id: {record_id}")


def _report_to_dict(report: EvaluationReport) -> dict:
    from dataclasses import asdict

    return asdict(report)
