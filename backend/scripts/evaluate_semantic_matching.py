"""Validate and evaluate the proposed semantic-matching dataset."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Sequence

from skills.semantic_matching import (
    MAX_SEQUENCE_TOKENS,
    MODEL_NAME,
    CandidatePairGroundTruth,
    RequirementGroundTruth,
    SentenceEncoder,
    _has_sufficient_practical_evidence,
    calibrate_threshold,
    score_candidates,
)
from skills.text_segments import TextSpan


_SPLITS = {"calibration", "held_out"}
_SEMANTIC_RELEVANCE = ("high", "medium", "low", "unrelated")
_LABEL_RATIONALES = {
    "semantic_relevance": "semantic_relevance_rationale",
    "context_eligible": "context_eligible_rationale",
    "practical_support": "practical_support_rationale",
}


def validate_dataset(dataset: dict) -> dict:
    """Validate schema, proposed labels, cross-record consistency, and splits."""
    required = {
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
    if not isinstance(dataset, dict) or not required.issubset(dataset):
        raise ValueError("Evaluation dataset is missing required schema fields")
    if dataset["schema_version"] != 2:
        raise ValueError("Unsupported evaluation dataset schema version")
    if not isinstance(dataset["dataset_id"], str) or not dataset["dataset_id"].strip():
        raise ValueError("dataset_id must be a non-empty string")
    if not isinstance(dataset["review_status"], str) or dataset["review_status"] not in {
        "pending_human_review",
        "reviewed",
    }:
        raise ValueError("Invalid evaluation dataset review_status")
    if dataset["review_status"] == "pending_human_review":
        if (
            not isinstance(dataset["dataset_status"], str)
            or not dataset["dataset_status"].startswith("draft_")
        ):
            raise ValueError("Pending datasets must have a draft dataset_status")
        review = dataset["review"]
        if (
            not isinstance(review, dict)
            or review.get("reviewer") is not None
            or review.get("reviewed_at") is not None
        ):
            raise ValueError("Pending datasets cannot contain completed review metadata")
    else:
        review = dataset["review"]
        if (
            dataset["dataset_status"] != "reviewed"
            or not isinstance(review, dict)
            or any(
                not isinstance(review.get(key), str) or not review[key].strip()
                for key in ("reviewer", "reviewed_at")
            )
        ):
            raise ValueError("Reviewed datasets require completed review metadata")

    model = dataset["model"]
    if (
        not isinstance(model, dict)
        or model.get("name") != MODEL_NAME
        or model.get("max_sequence_tokens") != MAX_SEQUENCE_TOKENS
    ):
        raise ValueError("Dataset model configuration does not match the evaluator")
    policy = dataset["split_policy"]
    if (
        not isinstance(policy, dict)
        or policy.get("name") != "concept_and_paraphrase_family_grouped"
        or not isinstance(policy.get("splits"), list)
        or any(not isinstance(split, str) for split in policy["splits"])
        or set(policy["splits"]) != _SPLITS
    ):
        raise ValueError("Dataset split_policy is invalid")

    requirements = dataset["requirements"]
    evidence = dataset["evidence"]
    pairs = dataset["candidate_pairs"]
    if not all(isinstance(items, list) for items in (requirements, evidence, pairs)):
        raise ValueError("Requirements, evidence, and candidate_pairs must be lists")
    if not all(isinstance(item, dict) for item in requirements + evidence + pairs):
        raise ValueError("Dataset records must be JSON objects")

    requirement_ids = [item.get("requirement_id") for item in requirements]
    evidence_ids = [item.get("evidence_id") for item in evidence]
    for label, identifiers in (
        ("requirement", requirement_ids),
        ("evidence", evidence_ids),
    ):
        if any(not isinstance(item, str) or not item.strip() for item in identifiers):
            raise ValueError(f"{label.title()} ids must be non-empty strings")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError(f"{label.title()} ids must be unique")
    requirement_by_id = {item["requirement_id"]: item for item in requirements}
    evidence_by_id = {item["evidence_id"]: item for item in evidence}

    for requirement in requirements:
        required_fields = (
            "text",
            "concept_id",
            "paraphrase_family_id",
            "split",
            "candidate_evidence_ids",
            "proposed_labels",
        )
        if any(field not in requirement for field in required_fields):
            raise ValueError("Requirement record is missing required fields")
        if not isinstance(requirement["text"], str) or not requirement["text"].strip():
            raise ValueError("Requirement text must not be empty")
        if (
            not isinstance(requirement["split"], str)
            or requirement["split"] not in _SPLITS
        ):
            raise ValueError("Requirement split must be calibration or held_out")
        candidate_ids = requirement["candidate_evidence_ids"]
        if (
            not isinstance(candidate_ids, list)
            or any(not isinstance(item, str) or not item for item in candidate_ids)
            or len(set(candidate_ids)) != len(candidate_ids)
        ):
            raise ValueError("candidate_evidence_ids must be unique non-empty strings")
        _validate_requirement_labels(requirement, requirement["proposed_labels"])
        if dataset["review_status"] == "pending_human_review":
            if "reviewed_labels" in requirement:
                raise ValueError("Pending datasets must not contain reviewed labels")
        else:
            if "reviewed_labels" not in requirement:
                raise ValueError("Reviewed datasets must contain reviewed_labels")
            _validate_requirement_labels(requirement, requirement["reviewed_labels"])

    for item in evidence:
        if any(field not in item for field in ("text", "split", "proposed_labels")):
            raise ValueError("Evidence record is missing required fields")
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError("Evidence text must not be empty")
        if not isinstance(item["split"], str) or item["split"] not in _SPLITS:
            raise ValueError("Evidence split must be calibration or held_out")
        if not isinstance(item["proposed_labels"], dict):
            raise ValueError("Evidence proposed_labels must be an object")

    pair_by_key = {}
    for pair in pairs:
        required_fields = (
            "requirement_id",
            "evidence_id",
            "split",
            "proposed_labels",
        )
        if any(field not in pair for field in required_fields):
            raise ValueError("Candidate-pair record is missing required fields")
        if any(
            not isinstance(pair[field], str) or not pair[field].strip()
            for field in ("requirement_id", "evidence_id")
        ):
            raise ValueError("Candidate-pair ids must be non-empty strings")
        key = (pair["requirement_id"], pair["evidence_id"])
        if key in pair_by_key:
            raise ValueError("Candidate pair ids must be unique")
        pair_by_key[key] = pair
        requirement = requirement_by_id.get(key[0])
        evidence_item = evidence_by_id.get(key[1])
        if requirement is None or evidence_item is None:
            raise ValueError("Candidate pair references an unknown record")
        if not isinstance(pair["split"], str) or pair["split"] not in _SPLITS:
            raise ValueError("Candidate-pair split must be calibration or held_out")
        if (
            pair["split"] != requirement["split"]
            or pair["split"] != evidence_item["split"]
        ):
            raise ValueError("Candidate pair, requirement, and evidence splits must match")
        if key[1] not in requirement["candidate_evidence_ids"]:
            raise ValueError("Candidate pair is absent from candidate_evidence_ids")
        _validate_pair_labels(pair["proposed_labels"])
        if dataset["review_status"] == "pending_human_review":
            if "reviewed_labels" in pair:
                raise ValueError("Pending datasets must not contain reviewed labels")
        else:
            if "reviewed_labels" not in pair:
                raise ValueError("Reviewed datasets must contain reviewed_labels")
            _validate_pair_labels(pair["reviewed_labels"])

    expected_pairs = {
        (requirement["requirement_id"], evidence_id)
        for requirement in requirements
        for evidence_id in requirement["candidate_evidence_ids"]
    }
    if set(pair_by_key) != expected_pairs:
        raise ValueError("Candidate-pair records must cover candidate_evidence_ids exactly")
    if set(evidence_by_id) != {evidence_id for _, evidence_id in pair_by_key}:
        raise ValueError("Every evidence record must belong to a candidate pair")
    if {item["split"] for item in requirements} != _SPLITS:
        raise ValueError("Both calibration and held_out requirements are required")

    _validate_group_splits(requirements)
    _validate_pair_requirement_consistency(
        requirements, pair_by_key, "proposed_labels"
    )
    if dataset["review_status"] == "reviewed":
        _validate_pair_requirement_consistency(
            requirements, pair_by_key, "reviewed_labels"
        )

    evidence_text_split = {}
    for item in evidence:
        normalized = " ".join(item["text"].casefold().split())
        previous_split = evidence_text_split.setdefault(normalized, item["split"])
        if previous_split != item["split"]:
            raise ValueError("Duplicate evidence text cannot cross evaluation splits")
    return dataset


def dataset_summary(dataset: dict) -> dict:
    """Summarize split sizes and the three pair-level label distributions."""
    labels_key = (
        "proposed_labels"
        if dataset["review_status"] == "pending_human_review"
        else "reviewed_labels"
    )
    dimensions = {
        "semantic_relevance": Counter(),
        "context_eligible": Counter(),
        "practical_support": Counter(),
    }
    for pair in dataset["candidate_pairs"]:
        labels = pair[labels_key]
        dimensions["semantic_relevance"][labels["semantic_relevance"]] += 1
        dimensions["context_eligible"][str(labels["context_eligible"]).lower()] += 1
        dimensions["practical_support"][str(labels["practical_support"]).lower()] += 1
    return {
        "dataset_id": dataset["dataset_id"],
        "review_status": dataset["review_status"],
        "requirements": len(dataset["requirements"]),
        "candidate_pairs": len(dataset["candidate_pairs"]),
        "evidence_records": len(dataset["evidence"]),
        "concepts_by_split": {
            split: len(
                {
                    item["concept_id"]
                    for item in dataset["requirements"]
                    if item["split"] == split
                }
            )
            for split in ("calibration", "held_out")
        },
        "proposed_label_distribution": {
            "semantic_relevance": {
                label: dimensions["semantic_relevance"][label]
                for label in _SEMANTIC_RELEVANCE
            },
            "context_eligible": {
                label: dimensions["context_eligible"][label]
                for label in ("true", "false")
            },
            "practical_support": {
                label: dimensions["practical_support"][label]
                for label in ("true", "false")
            },
        },
    }


def evaluate_dataset(
    dataset_path: Path,
    *,
    encoder: SentenceEncoder | None = None,
) -> dict:
    """Calibrate practical-support threshold and report held-out dimensions."""
    dataset = _load_dataset(dataset_path)
    if dataset["review_status"] != "reviewed":
        raise ValueError("Evaluation and threshold calibration require reviewed labels")

    requirements = {
        item["requirement_id"]: TextSpan(
            id=item["requirement_id"],
            text=item["text"],
            start=0,
            end=len(item["text"]),
        )
        for item in dataset["requirements"]
    }
    evidence = {
        item["evidence_id"]: TextSpan(
            id=item["evidence_id"],
            text=item["text"],
            start=0,
            end=len(item["text"]),
            section=item.get("section"),
        )
        for item in dataset["evidence"]
    }
    scored_by_split = {}
    for split in ("calibration", "held_out"):
        split_requirements = [
            requirements[item["requirement_id"]]
            for item in dataset["requirements"]
            if item["split"] == split
        ]
        split_evidence = [
            evidence[item["evidence_id"]]
            for item in dataset["evidence"]
            if item["split"] == split
        ]
        split_pairs = [
            (item["requirement_id"], item["evidence_id"])
            for item in dataset["candidate_pairs"]
            if item["split"] == split
        ]
        scored_by_split[split] = score_candidates(
            split_requirements,
            split_evidence,
            encoder=encoder,
            evaluation_mode=True,
            candidate_pairs=split_pairs,
        )

    requirement_labels = [
        RequirementGroundTruth(
            requirement_id=item["requirement_id"],
            supported=item["reviewed_labels"]["supported"],
            supporting_evidence_ids=tuple(
                item["reviewed_labels"]["supporting_evidence_ids"]
            ),
        )
        for item in dataset["requirements"]
        if item["split"] == "calibration"
    ]
    pair_labels = [
        CandidatePairGroundTruth(
            requirement_id=item["requirement_id"],
            evidence_id=item["evidence_id"],
            relevant=item["reviewed_labels"]["practical_support"],
        )
        for item in dataset["candidate_pairs"]
        if item["split"] == "calibration"
    ]
    calibration = calibrate_threshold(
        scored_by_split["calibration"], requirement_labels, pair_labels
    )
    threshold = calibration.selected_threshold

    heldout_pairs = [
        pair
        for pair in dataset["candidate_pairs"]
        if pair["split"] == "held_out"
    ]
    heldout_candidates = {
        (candidate.requirement.id, candidate.evidence.id): candidate
        for candidate in scored_by_split["held_out"]
    }
    label_key = "reviewed_labels"
    context_truth = {}
    context_prediction = {}
    support_truth = {}
    support_prediction = {}
    scores_by_relevance = {label: [] for label in _SEMANTIC_RELEVANCE}
    relevance_score_pairs = []
    for pair in heldout_pairs:
        key = (pair["requirement_id"], pair["evidence_id"])
        candidate = heldout_candidates[key]
        labels = pair[label_key]
        score = candidate.similarity
        if score is None:
            raise ValueError("Evaluation candidates must have a similarity score")
        context_truth[key] = labels["context_eligible"]
        context_prediction[key] = candidate.context_eligible
        support_truth[key] = labels["practical_support"]
        support_prediction[key] = (
            candidate.context_eligible
            and score >= threshold
            and _has_sufficient_practical_evidence(candidate.evidence.text)
        )
        relevance = labels["semantic_relevance"]
        scores_by_relevance[relevance].append(score)
        relevance_score_pairs.append((relevance, score))

    requirement_truth = {}
    requirement_prediction = {}
    for item in dataset["requirements"]:
        if item["split"] != "held_out":
            continue
        requirement_id = item["requirement_id"]
        requirement_truth[requirement_id] = item[label_key]["supported"]
        requirement_prediction[requirement_id] = any(
            prediction
            for (candidate_requirement_id, _), prediction in support_prediction.items()
            if candidate_requirement_id == requirement_id
        )

    semantic_relevance = _relevance_ranking_metrics(
        relevance_score_pairs, scores_by_relevance
    )
    return {
        "dataset_id": dataset["dataset_id"],
        "review_status": dataset["review_status"],
        "threshold_calibration": {
            "selected_threshold": threshold,
            "selection_method": calibration.selection_method,
            "threshold_values_evaluated": calibration.threshold_values_evaluated,
            "calibration_requirement_metrics": asdict(
                calibration.calibration_requirement_metrics
            ),
        },
        "held_out": {
            "semantic_relevance": semantic_relevance,
            "context_eligibility": _binary_metrics(
                context_truth, context_prediction
            ),
            "practical_support": {
                "candidate_pair_metrics": _binary_metrics(
                    support_truth, support_prediction
                ),
                "requirement_metrics": _binary_metrics(
                    requirement_truth, requirement_prediction
                ),
            },
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate or evaluate the semantic-matching dataset."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--validate-draft",
        action="store_true",
        help="Validate a pending-review dataset without embeddings or calibration.",
    )
    args = parser.parse_args(argv)
    dataset = _load_dataset(args.dataset)
    if args.validate_draft:
        if dataset["review_status"] != "pending_human_review":
            raise ValueError("--validate-draft requires pending_human_review status")
        print(
            json.dumps(
                {
                    "validation": "passed",
                    "model_evaluation": "not_run",
                    **dataset_summary(dataset),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    print(json.dumps(evaluate_dataset(args.dataset), indent=2, sort_keys=True))
    return 0


def _load_dataset(dataset_path: Path) -> dict:
    with dataset_path.open("r", encoding="utf-8") as handle:
        return validate_dataset(json.load(handle))


def _validate_requirement_labels(requirement: dict, labels: dict) -> None:
    if not isinstance(labels, dict) or not isinstance(labels.get("supported"), bool):
        raise ValueError("Requirement practical-support label must be boolean")
    supporting = labels.get("supporting_evidence_ids")
    if (
        not isinstance(supporting, list)
        or any(not isinstance(item, str) or not item for item in supporting)
        or len(set(supporting)) != len(supporting)
    ):
        raise ValueError("supporting_evidence_ids must be unique non-empty strings")
    if labels["supported"] != bool(supporting):
        raise ValueError("Requirement support status and evidence ids disagree")
    if not set(supporting).issubset(set(requirement["candidate_evidence_ids"])):
        raise ValueError("Supporting evidence must be a candidate for the requirement")
    _validate_rationale(labels.get("rationale"), "Requirement support rationale")


def _validate_pair_labels(labels: dict) -> None:
    if not isinstance(labels, dict):
        raise ValueError("Candidate-pair proposed_labels must be an object")
    missing = (
        {"semantic_relevance", "context_eligible", "practical_support"}
        | set(_LABEL_RATIONALES.values())
    ) - set(labels)
    if missing:
        raise ValueError(
            "Candidate-pair labels are missing: " + ", ".join(sorted(missing))
        )
    if labels["semantic_relevance"] not in _SEMANTIC_RELEVANCE:
        raise ValueError("semantic_relevance must be high, medium, low, or unrelated")
    if not isinstance(labels["context_eligible"], bool):
        raise ValueError("context_eligible must be boolean")
    if not isinstance(labels["practical_support"], bool):
        raise ValueError("practical_support must be boolean")
    if labels["practical_support"] and not labels["context_eligible"]:
        raise ValueError("Practical support requires context eligibility")
    for field, rationale_field in _LABEL_RATIONALES.items():
        _validate_rationale(
            labels[rationale_field], f"{field} rationale"
        )


def _validate_rationale(rationale: object, label: str) -> None:
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError(f"{label} must be a non-empty string")


def _validate_pair_requirement_consistency(
    requirements: list[dict],
    pair_by_key: dict,
    labels_key: str,
) -> None:
    for requirement in requirements:
        requirement_id = requirement["requirement_id"]
        labels = requirement[labels_key]
        supporting_pair_ids = {
            evidence_id
            for (candidate_requirement_id, evidence_id), pair in pair_by_key.items()
            if candidate_requirement_id == requirement_id
            and pair[labels_key]["practical_support"]
        }
        if (
            labels["supported"] != bool(supporting_pair_ids)
            or set(labels["supporting_evidence_ids"]) != supporting_pair_ids
        ):
            raise ValueError(
                "Requirement support labels must match pair practical_support labels"
            )


def _validate_group_splits(requirements: list[dict]) -> None:
    for field in ("concept_id", "paraphrase_family_id"):
        split_by_group = {}
        for requirement in requirements:
            group = requirement.get(field)
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f"{field} must be a non-empty string")
            split = requirement["split"]
            if group in split_by_group and split_by_group[group] != split:
                raise ValueError(f"{field} leakage across evaluation splits")
            split_by_group[group] = split


def _binary_metrics(truth: dict, prediction: dict) -> dict:
    if set(truth) != set(prediction):
        raise ValueError("Evaluation predictions must cover the labeled records")
    true_positive = sum(truth[key] and prediction[key] for key in truth)
    false_positive = sum(not truth[key] and prediction[key] for key in truth)
    true_negative = sum(not truth[key] and not prediction[key] for key in truth)
    false_negative = sum(truth[key] and not prediction[key] for key in truth)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    count = len(truth)
    return {
        "count": count,
        "true_positives": true_positive,
        "false_positives": false_positive,
        "true_negatives": true_negative,
        "false_negatives": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (true_positive + true_negative) / count if count else 0.0,
    }


def _relevance_ranking_metrics(
    relevance_scores: list[tuple[str, float]],
    scores_by_relevance: dict[str, list[float]],
) -> dict:
    rank = {
        label: len(_SEMANTIC_RELEVANCE) - index
        for index, label in enumerate(_SEMANTIC_RELEVANCE)
    }
    correct = 0.0
    comparisons = 0
    for (left_label, left_score), (right_label, right_score) in combinations(
        relevance_scores, 2
    ):
        if left_label == right_label:
            continue
        comparisons += 1
        if left_score == right_score:
            correct += 0.5
        elif (left_score > right_score) == (rank[left_label] > rank[right_label]):
            correct += 1.0
    return {
        "pairwise_rank_accuracy": correct / comparisons if comparisons else None,
        "pairwise_comparisons": comparisons,
        "similarity_by_label": {
            label: {
                "count": len(scores),
                "mean_similarity": sum(scores) / len(scores) if scores else None,
            }
            for label, scores in scores_by_relevance.items()
        },
        "ranking_order": list(_SEMANTIC_RELEVANCE),
    }


if __name__ == "__main__":
    raise SystemExit(main())
