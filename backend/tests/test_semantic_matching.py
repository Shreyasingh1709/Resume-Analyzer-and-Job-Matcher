import copy
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
from pathlib import Path
import sys
import threading
import time
import types

import pytest

from skills.semantic_matching import (
    CandidatePairGroundTruth,
    RequirementGroundTruth,
    SemanticCandidate,
    SemanticClassification,
    _SentenceTransformerEncoder,
    _action_has_nearby_artifact,
    _practical_evidence_strength,
    calibrate_threshold,
    cosine_similarity,
    evaluate_dataset,
    score_candidates,
    select_semantic_assessments,
)
from skills.text_segments import (
    TextSpan,
    extract_evidence_clauses,
    extract_requirement_sentences,
    split_clauses,
)
import scripts.evaluate_semantic_matching as semantic_evaluator
from scripts.evaluate_semantic_matching import (
    dataset_summary,
    evaluate_dataset as evaluate_proposed_dataset,
    validate_dataset,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "semantic_evaluation.json"


class MockEncoder:
    def __init__(self, mapping=None, *, words_per_window=256):
        self.mapping = mapping or {}
        self.words_per_window = words_per_window
        self.encoded_batches = []

    def windows(self, text, *, max_tokens, overlap_tokens):
        words = text.split()
        if len(words) <= min(max_tokens, self.words_per_window):
            return [text]
        capacity = min(max_tokens, self.words_per_window)
        overlap = min(overlap_tokens, capacity - 1)
        windows = []
        start = 0
        while start < len(words):
            end = min(start + capacity, len(words))
            windows.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start = end - overlap
        return windows

    def encode(self, texts):
        self.encoded_batches.append(list(texts))
        return [self.mapping.get(text, [1.0, 0.0]) for text in texts]


class FakeOffsetTokenizer:
    def __call__(
        self,
        text,
        *,
        add_special_tokens=True,
        truncation=False,
        return_offsets_mapping=False,
    ):
        offsets = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
        input_ids = list(range(len(offsets)))
        if add_special_tokens:
            input_ids = [-1] + input_ids + [-1]
            offsets = [(0, 0)] + offsets + [(0, 0)]
        result = {"input_ids": input_ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


class FakeModel:
    tokenizer = FakeOffsetTokenizer()


def span(identifier, text, *, start=0, section=None):
    return TextSpan(
        id=identifier,
        text=text,
        start=start,
        end=start + len(text),
        section=section,
    )


def test_cosine_similarity_and_invalid_vectors():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 1.0], [1.0, 1.0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        cosine_similarity([0.0], [1.0])
    with pytest.raises(ValueError):
        cosine_similarity([math.nan], [1.0])


def test_segmentation_preserves_offsets_sections_and_clause_boundaries():
    text = "Projects\nBuilt backend endpoints using FastAPI, but planned a report.\n"
    clauses = extract_evidence_clauses(text)
    assert [item.text for item in clauses] == [
        "Built backend endpoints using FastAPI",
        "planned a report.",
    ]
    assert [item.section for item in clauses] == ["Projects", "Projects"]
    for item in clauses:
        assert text[item.start:item.end] == item.text

    requirement_text = "Experience building RESTful services.\nCreate robust APIs!"
    requirements = extract_requirement_sentences(requirement_text)
    assert [item.text for item in requirements] == [
        "Experience building RESTful services.",
        "Create robust APIs!",
    ]
    for item in requirements:
        assert requirement_text[item.start:item.end] == item.text
    assert [item.text for item in split_clauses(clauses[0])] == [
        "Built backend endpoints using FastAPI"
    ]


def test_context_gate_rejects_learning_and_future_but_accepts_practical_evidence():
    requirement = span("r1", "Build RESTful services.")
    evidence = [
        span("e1", "Developed backend endpoints using FastAPI.", section="Projects"),
        span("e2", "Interested in learning Python.", section="Summary"),
        span("e3", "A dashboard will be built using Python.", section="Projects"),
        span("e4", "Created familiarity with Python."),
        span("e5", "I plan to use Python."),
        span("e6", "I want to build a dashboard using Python."),
        span("e7", "I will use Python for data analysis."),
        span("e8", "Python, SQL, Machine Learning.", section="Skills"),
    ]
    encoder = MockEncoder()
    candidates = score_candidates([requirement], evidence, encoder=encoder)
    assert [item.context_eligible for item in candidates] == [
        True, False, False, False, False, False, False, False
    ]
    assert [item.reason_code for item in candidates] == [
        None,
        "learning_or_familiarity_statement",
        "future_or_planned_action",
        "action_without_technical_artifact",
        "future_or_planned_action",
        "future_or_planned_action",
        "future_or_planned_action",
        "no_practical_action",
    ]
    assert candidates[1].similarity is None
    assert candidates[2].similarity is None

    assessments = select_semantic_assessments([requirement], candidates, threshold=0.8)
    assert assessments[0].classification is SemanticClassification.SEMANTIC
    assert assessments[0].evidence.id == "e1"


def test_machine_learning_is_not_mistaken_for_a_learning_intention():
    requirement = span("r1", "Build machine learning models.")
    evidence = span(
        "e1",
        "Developed machine learning models using Python.",
        section="Projects",
    )
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]
    assert candidate.context_eligible is True
    assert candidate.reason_code is None


@pytest.mark.parametrize(
    "text",
    [
        "Built a hiring plan; the backend pipeline was mentioned.",
        "Built a hiring plan. Later, the backend pipeline was mentioned.",
    ],
)
def test_artifact_in_another_clause_does_not_support_action(text):
    requirement = span("r1", "Build RESTful services.")
    evidence = span("e1", text)
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]
    assert candidate.context_eligible is False
    assert candidate.reason_code == "action_without_technical_artifact"


@pytest.mark.parametrize(
    "text",
    [
        "Developed backend endpoints using FastAPI.",
        "Built data pipelines with Python.",
    ],
)
def test_practical_action_and_artifact_in_same_clause_remain_eligible(text):
    requirement = span("r1", "Build RESTful services.")
    evidence = span("e1", text)
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]
    assert candidate.context_eligible is True
    assert candidate.reason_code is None


def test_ml_model_training_and_evaluation_is_practical_evidence():
    requirement = span(
        "r-ml", "Develop and evaluate machine-learning models for classification tasks."
    )
    evidence = span(
        "e-ml",
        "Trained and evaluated a gradient-boosted classifier with scikit-learn.",
        start=40,
    )
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]
    assessment = select_semantic_assessments(
        [requirement], [candidate], threshold=0.5
    )[0]

    assert candidate.context_eligible is True
    assert assessment.classification is SemanticClassification.SEMANTIC
    assert assessment.evidence is evidence
    assert assessment.evidence.text == evidence.text
    assert assessment.evidence.start == 40
    assert assessment.evidence.end == 40 + len(evidence.text)


def test_pytest_integration_execution_is_practical_evidence():
    requirement = span(
        "r-testing", "Design and run automated integration tests for backend services."
    )
    evidence = span(
        "e-pytest",
        "Wrote, ran, and maintained automated pytest integration tests for backend services.",
        start=25,
    )
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]
    assessment = select_semantic_assessments(
        [requirement], [candidate], threshold=0.5
    )[0]

    assert candidate.context_eligible is True
    assert assessment.evidence is evidence
    assert assessment.evidence.start == 25
    assert assessment.evidence.end == 25 + len(evidence.text)


def test_future_ml_intention_remains_ineligible():
    requirement = span("r-ml", "Develop machine-learning models.")
    evidence = span(
        "e-future",
        "Plan to build machine-learning models in a future project.",
    )
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]

    assert candidate.context_eligible is False
    assert candidate.reason_code == "future_or_planned_action"


def test_api_specification_is_not_practical_and_implementation_is_selected():
    requirement = span("r-api", "Build and maintain REST APIs.")
    specification = span(
        "e-spec",
        "Built a backend service design and documented an API specification "
        "without implementing endpoints.",
        start=10,
    )
    implementation = span(
        "e-implementation",
        "Built REST endpoints with FastAPI, then maintained them through route updates.",
        start=80,
    )
    mapping = {
        requirement.text: [1.0, 0.0],
        specification.text: [0.99, math.sqrt(1 - 0.99**2)],
        implementation.text: [0.65, math.sqrt(1 - 0.65**2)],
    }
    candidates = score_candidates(
        [requirement],
        [specification, implementation],
        encoder=MockEncoder(mapping),
        evaluation_mode=True,
    )
    assessment = select_semantic_assessments(
        [requirement], candidates, threshold=0.5
    )[0]

    assert candidates[0].context_eligible is False
    assert candidates[0].reason_code == "documentation_or_planning_only"
    assert candidates[0].similarity == pytest.approx(0.99)
    assert candidates[1].context_eligible is True
    assert _practical_evidence_strength(specification.text) == 0
    assert _practical_evidence_strength(implementation.text) == 2
    assert assessment.evidence is implementation
    assert assessment.evidence.start == 80
    assert assessment.evidence.end == 80 + len(implementation.text)


def test_weak_high_similarity_evidence_cannot_outweigh_implementation():
    requirement = span("r-api", "Implement REST APIs.")
    generic_use = span("e-use", "Used REST APIs in academic projects.")
    implementation = span(
        "e-implementation", "Implemented REST endpoints with FastAPI."
    )
    mapping = {
        requirement.text: [1.0, 0.0],
        generic_use.text: [0.99, math.sqrt(1 - 0.99**2)],
        implementation.text: [0.65, math.sqrt(1 - 0.65**2)],
    }
    candidates = score_candidates(
        [requirement],
        [generic_use, implementation],
        encoder=MockEncoder(mapping),
    )
    assessment = select_semantic_assessments(
        [requirement], candidates, threshold=0.5
    )[0]

    candidate_by_id = {item.evidence.id: item for item in candidates}
    assert candidate_by_id["e-use"].similarity == pytest.approx(0.99)
    assert candidate_by_id["e-use"].context_eligible is False
    assert candidate_by_id["e-use"].reason_code == "insufficient_practical_evidence"
    assert assessment.evidence is implementation
    assert assessment.similarity == pytest.approx(0.65)


def test_weak_only_high_similarity_candidate_cannot_become_practical_match():
    requirement = span("r-api", "Implement REST APIs.")
    evidence = span("e-use", "Used REST APIs in academic projects.")
    mapping = {
        requirement.text: [1.0, 0.0],
        evidence.text: [1.0, 0.0],
    }
    candidate = score_candidates(
        [requirement],
        [evidence],
        encoder=MockEncoder(mapping),
    )[0]
    assessment = select_semantic_assessments(
        [requirement], [candidate], threshold=0.5
    )[0]

    assert candidate.similarity == pytest.approx(1.0)
    assert candidate.reason_code == "insufficient_practical_evidence"
    assert assessment.classification is None
    assert assessment.reason_code == "insufficient_practical_evidence"

    manually_eligible_candidate = SemanticCandidate(
        requirement, evidence, 1.0, True, None
    )
    manual_assessment = select_semantic_assessments(
        [requirement], [manually_eligible_candidate], threshold=0.5
    )[0]
    assert manual_assessment.classification is None
    assert manual_assessment.reason_code == "insufficient_practical_evidence"


def test_implemented_rest_api_matches_when_similarity_clears_threshold():
    requirement = span("r-api", "Implement REST APIs.")
    evidence = span(
        "e-implementation", "Implemented REST endpoints with FastAPI."
    )
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]
    assessment = select_semantic_assessments(
        [requirement], [candidate], threshold=0.5
    )[0]

    assert candidate.similarity == pytest.approx(1.0)
    assert assessment.classification is SemanticClassification.SEMANTIC
    assert assessment.evidence is evidence


def test_stronger_completed_evidence_ranks_before_implementation():
    requirement = span("r-api", "Build and maintain REST APIs.")
    implementation = span(
        "e-implementation", "Implemented REST API endpoints with FastAPI."
    )
    maintenance = span(
        "e-maintenance",
        "Maintained and debugged REST API endpoints in production.",
    )
    mapping = {
        requirement.text: [1.0, 0.0],
        implementation.text: [0.99, math.sqrt(1 - 0.99**2)],
        maintenance.text: [0.65, math.sqrt(1 - 0.65**2)],
    }
    candidates = score_candidates(
        [requirement],
        [implementation, maintenance],
        encoder=MockEncoder(mapping),
    )
    assessment = select_semantic_assessments(
        [requirement], candidates, threshold=0.5
    )[0]

    assert _practical_evidence_strength(implementation.text) == 1
    assert _practical_evidence_strength(maintenance.text) == 2
    assert assessment.evidence is maintenance
    assert assessment.similarity == pytest.approx(0.65)


@pytest.mark.parametrize(
    "text",
    [
        "Maintained a test plan.",
        "Validated an API specification.",
        "Discussed debugging microservices with the team.",
        "Familiar with debugging API services.",
        "Expert at debugging API services.",
        "Experienced in maintaining API endpoints.",
        "Plan to validate API endpoints.",
        "Currently debugging API endpoints.",
    ],
)
def test_planning_claims_and_uncompleted_actions_have_no_practical_strength(text):
    assert _practical_evidence_strength(text) == 0


def test_api_specification_alone_cannot_become_practical_match():
    requirement = span("r-api", "Build and maintain REST APIs.")
    specification = span(
        "e-spec",
        "Built an API specification and documented endpoint behavior without "
        "implementing endpoints.",
    )
    candidates = score_candidates(
        [requirement],
        [specification],
        encoder=MockEncoder(),
        evaluation_mode=True,
    )
    assessment = select_semantic_assessments(
        [requirement], candidates, threshold=0.5
    )[0]

    assert candidates[0].similarity == pytest.approx(1.0)
    assert candidates[0].reason_code == "documentation_or_planning_only"
    assert _practical_evidence_strength(specification.text) == 0
    assert assessment.classification is None


def test_calibration_evidence_selection_prefers_practical_strength():
    requirement = span("r-api", "Implement REST APIs.")
    generic_use = span("e-use", "Used a REST endpoint during a project.")
    implementation = span(
        "e-implementation", "Implemented REST endpoints with FastAPI."
    )
    candidates = [
        SemanticCandidate(requirement, generic_use, 0.99, True, None),
        SemanticCandidate(requirement, implementation, 0.65, True, None),
    ]
    calibration = calibrate_threshold(
        candidates,
        [RequirementGroundTruth("r-api", True, ("e-implementation",))],
        [
            CandidatePairGroundTruth("r-api", "e-use", False),
            CandidatePairGroundTruth("r-api", "e-implementation", True),
        ],
    )

    assert calibration.selected_threshold == pytest.approx(0.65)
    assert calibration.selection_method == (
        "maximum_calibration_requirement_f1_then_precision"
    )
    assert calibration.calibration_requirement_metrics.f1 == pytest.approx(1.0)
    assert (
        calibration.calibration_requirement_metrics.evidence_selection_accuracy
        == 1.0
    )


def test_test_plan_review_is_not_execution_but_pytest_run_is():
    requirement = span(
        "r-testing", "Design and run automated integration tests."
    )
    plan_review = span(
        "e-plan",
        "Reviewed a test plan and discussed quality practices with the team.",
    )
    execution = span(
        "e-execution",
        "Wrote, ran, and maintained automated pytest integration tests.",
    )
    review_action = re.search(r"reviewed", plan_review.text, re.IGNORECASE)
    assert review_action is not None
    assert _action_has_nearby_artifact(plan_review.text, review_action)

    mapping = {
        requirement.text: [1.0, 0.0],
        plan_review.text: [0.99, math.sqrt(1 - 0.99**2)],
        execution.text: [0.65, math.sqrt(1 - 0.65**2)],
    }
    candidates = score_candidates(
        [requirement],
        [plan_review, execution],
        encoder=MockEncoder(mapping),
        evaluation_mode=True,
    )
    assessment = select_semantic_assessments(
        [requirement], candidates, threshold=0.5
    )[0]

    candidate_by_id = {item.evidence.id: item for item in candidates}
    assert candidate_by_id["e-plan"].context_eligible is False
    assert candidate_by_id["e-plan"].reason_code == "documentation_or_planning_only"
    assert _practical_evidence_strength(plan_review.text) == 0
    assert candidate_by_id["e-execution"].context_eligible is True
    assert _practical_evidence_strength(execution.text) == 2
    assert assessment.evidence is execution


def test_test_plan_review_alone_cannot_become_practical_match():
    requirement = span(
        "r-testing", "Design and run automated integration tests."
    )
    plan_review = span(
        "e-plan",
        "Reviewed a test plan and discussed quality practices with the team.",
    )
    candidates = score_candidates(
        [requirement],
        [plan_review],
        encoder=MockEncoder(),
        evaluation_mode=True,
    )
    assessment = select_semantic_assessments(
        [requirement], candidates, threshold=0.5
    )[0]

    assert candidates[0].reason_code == "documentation_or_planning_only"
    assert assessment.classification is None


def test_microservice_deployment_is_not_software_testing_support():
    requirement = span(
        "r-testing",
        "Design and run automated integration tests to ensure software quality.",
    )
    deployment = span(
        "e-microservice",
        "Deployed a containerized microservice to a production environment.",
    )
    mapping = {
        requirement.text: [1.0, 0.0],
        deployment.text: [0.0, 1.0],
    }
    candidate = score_candidates(
        [requirement], [deployment], encoder=MockEncoder(mapping)
    )[0]
    assessment = select_semantic_assessments(
        [requirement], [candidate], threshold=0.5
    )[0]

    assert candidate.context_eligible is True
    assert candidate.reason_code is None
    assert _practical_evidence_strength(deployment.text) == 2
    assert assessment.classification is None
    assert assessment.reason_code == "below_similarity_threshold"


def test_explicitly_ongoing_ml_work_is_not_completed_practical_evidence():
    requirement = span("r-ml", "Develop and evaluate classification models.")
    evidence = span(
        "e-ongoing",
        "Currently developing and testing machine-learning classification models.",
    )
    mapping = {
        requirement.text: [1.0, 0.0],
        evidence.text: [1.0, 0.0],
    }
    candidate = score_candidates(
        [requirement],
        [evidence],
        encoder=MockEncoder(mapping),
    )[0]
    assessment = select_semantic_assessments(
        [requirement], [candidate], threshold=0.5
    )[0]

    assert candidate.similarity == pytest.approx(1.0)
    assert candidate.context_eligible is False
    assert candidate.reason_code == "ongoing_or_in_progress_action"
    assert assessment.classification is None
    assert assessment.reason_code == "ongoing_or_in_progress_action"


def test_simple_present_current_responsibilities_remain_eligible():
    requirement = span("r-api", "Maintain REST APIs.")
    evidence = span(
        "e-maintenance",
        "Maintains REST API endpoints for production services.",
    )
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]
    assessment = select_semantic_assessments(
        [requirement], [candidate], threshold=0.5
    )[0]

    assert candidate.context_eligible is True
    assert assessment.classification is SemanticClassification.SEMANTIC


def test_evaluation_mode_embeds_rejected_candidates_and_retains_reason():
    requirement = span("r1", "Use Python to automate data workflows.")
    evidence = span("e1", "Interested in learning Python.")
    inference_encoder = MockEncoder()
    inference_result = score_candidates(
        [requirement], [evidence], encoder=inference_encoder
    )
    assert inference_result[0].similarity is None
    assert inference_encoder.encoded_batches == []

    evaluation_encoder = MockEncoder()
    evaluation_result = score_candidates(
        [requirement],
        [evidence],
        encoder=evaluation_encoder,
        evaluation_mode=True,
    )
    assert evaluation_result[0].similarity == pytest.approx(1.0)
    assert evaluation_result[0].context_eligible is False
    assert evaluation_result[0].reason_code == "learning_or_familiarity_statement"
    assert evaluation_encoder.encoded_batches


def test_candidate_scoring_deduplicates_embeddings_but_keeps_occurrences():
    requirement = span("r1", "Build RESTful services.")
    evidence = [
        span("e1", "Developed backend endpoints using FastAPI.", start=10),
        span("e2", "Developed backend endpoints using FastAPI.", start=80),
    ]
    encoder = MockEncoder()
    candidates = score_candidates([requirement], evidence, encoder=encoder)
    assert len(candidates) == 2
    assert [item.evidence.id for item in candidates] == ["e1", "e2"]
    assert len(encoder.encoded_batches) == 1
    assert len(encoder.encoded_batches[0]) == 2


def test_empty_inputs_do_not_load_or_call_encoder():
    encoder = MockEncoder()
    assert score_candidates([], [], encoder=encoder) == []
    assert score_candidates([span("r1", "Build APIs.")], [], encoder=encoder) == []
    assert encoder.encoded_batches == []


def test_candidate_pair_filter_and_deterministic_selection():
    requirement = span("r1", "Build RESTful services.")
    evidence = [
        span("e-later", "Developed backend endpoints using FastAPI.", start=30),
        span("e-first", "Implemented HTTP APIs in a project.", start=5),
        span("unused", "Used Python for a data pipeline.", start=70),
    ]
    mapping = {
        requirement.text: [1.0, 0.0],
        evidence[0].text: [0.8, 0.6],
        evidence[1].text: [0.8, 0.6],
        evidence[2].text: [0.0, 1.0],
    }
    candidates = score_candidates(
        [requirement],
        evidence,
        encoder=MockEncoder(mapping),
        candidate_pairs=[("r1", "e-later"), ("r1", "e-first")],
    )
    assert [item.evidence.id for item in candidates] == ["e-first", "e-later"]
    assessment = select_semantic_assessments(
        [requirement], candidates, threshold=0.8
    )[0]
    assert assessment.classification is SemanticClassification.SEMANTIC
    assert assessment.evidence.id == "e-first"
    assert assessment.similarity == pytest.approx(0.8)


def test_long_input_is_windowed_without_losing_source_span():
    text = " ".join(f"token{index}" for index in range(600))
    requirement = span("r-long", text)
    evidence = span("e1", "Built a dashboard using Plotly.")
    encoder = MockEncoder(words_per_window=120)
    candidates = score_candidates([requirement], [evidence], encoder=encoder)
    assert candidates[0].requirement.text == text
    windows = encoder.encoded_batches[0]
    long_windows = [item for item in windows if item.startswith("token")]
    assert len(long_windows) > 1
    recovered_tokens = set(" ".join(long_windows).split())
    assert recovered_tokens == set(text.split())
    assert all(len(item.split()) <= 256 for item in windows)


def test_model_tokenizer_windows_respect_special_token_limit_and_overlap():
    text = " ".join(f"token{index}" for index in range(600))
    encoder = _SentenceTransformerEncoder(FakeModel())
    windows = encoder.windows(
        text,
        max_tokens=256,
        overlap_tokens=32,
    )
    assert len(windows) > 1
    assert all(
        len(FakeOffsetTokenizer()(window)["input_ids"]) <= 256
        for window in windows
    )
    assert set(" ".join(windows).split()) == set(text.split())
    first_tokens = set(windows[0].split())
    second_tokens = set(windows[1].split())
    assert len(first_tokens.intersection(second_tokens)) == 32


def test_concurrent_first_encoder_access_initializes_model_once(monkeypatch):
    monkeypatch.setattr(_SentenceTransformerEncoder, "_instance", None)
    load_count = 0
    load_count_lock = threading.Lock()

    def fake_sentence_transformer(model_name, *, device):
        nonlocal load_count
        with load_count_lock:
            load_count += 1
        time.sleep(0.05)
        return FakeModel()

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = fake_sentence_transformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    start_barrier = threading.Barrier(8)

    def access_encoder():
        start_barrier.wait()
        return _SentenceTransformerEncoder.get()

    with ThreadPoolExecutor(max_workers=8) as executor:
        encoders = list(executor.map(lambda _: access_encoder(), range(8)))

    assert load_count == 1
    assert all(encoder is encoders[0] for encoder in encoders)


def test_failed_encoder_initialization_leaves_singleton_retryable(monkeypatch):
    monkeypatch.setattr(_SentenceTransformerEncoder, "_instance", None)
    load_count = 0

    def fail_once_then_load(model_name, *, device):
        nonlocal load_count
        load_count += 1
        if load_count == 1:
            raise RuntimeError("mock model initialization failure")
        return FakeModel()

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = fail_once_then_load
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    with pytest.raises(RuntimeError, match="mock model initialization failure"):
        _SentenceTransformerEncoder.get()
    assert _SentenceTransformerEncoder._instance is None

    encoder = _SentenceTransformerEncoder.get()

    assert isinstance(encoder, _SentenceTransformerEncoder)
    assert load_count == 2


def test_invalid_spans_and_candidate_pairs_raise_errors():
    requirement = span("r1", "Build APIs.")
    with pytest.raises(ValueError):
        score_candidates([requirement, requirement], [], encoder=MockEncoder())
    with pytest.raises(ValueError):
        score_candidates(
            [requirement],
            [span("e1", "Developed APIs.")],
            encoder=MockEncoder(),
            candidate_pairs=[("missing", "e1")],
        )
    with pytest.raises(ValueError):
        TextSpan(id="", text="x", start=0, end=1)
    with pytest.raises(ValueError):
        score_candidates(
            [requirement],
            [span("e1", "Developed APIs.")],
            encoder=MockEncoder(),
            candidate_pairs=[["r1", "e1"]],
        )


def test_requirement_and_evidence_ids_have_separate_namespaces():
    requirement = span("same-id", "Build an API.")
    evidence = span("same-id", "Built backend endpoints.")
    candidate = score_candidates(
        [requirement], [evidence], encoder=MockEncoder()
    )[0]
    assert candidate.requirement.id == candidate.evidence.id
    assert candidate.similarity == pytest.approx(1.0)


def test_threshold_calibration_uses_requirement_f1_then_precision():
    requirement = span("r1", "Build RESTful services.")
    unsupported_requirement = span("r2", "Deploy data pipelines.")
    evidence_positive = span("e1", "Developed backend endpoints.")
    evidence_negative = span(
        "e2",
        "Built REST endpoints, then documented an API specification.",
    )
    evidence_false_positive = span("e3", "Built a dashboard.")
    candidates = [
        SemanticCandidate(requirement, evidence_positive, 0.9, True, None),
        SemanticCandidate(
            requirement, evidence_negative, 0.95, False,
            "learning_or_familiarity_statement",
        ),
        SemanticCandidate(
            unsupported_requirement, evidence_false_positive, 0.85, True, None
        ),
    ]
    calibration = calibrate_threshold(
        candidates,
        [
            RequirementGroundTruth("r1", True, ("e1",)),
            RequirementGroundTruth("r2", False, ()),
        ],
        [
            CandidatePairGroundTruth("r1", "e1", True),
            CandidatePairGroundTruth("r1", "e2", False),
            CandidatePairGroundTruth("r2", "e3", False),
        ],
    )
    assert calibration.selected_threshold == pytest.approx(0.9)
    assert calibration.selection_method == (
        "maximum_calibration_requirement_f1_then_precision"
    )
    assert calibration.calibration_requirement_metrics.f1 == pytest.approx(1.0)
    assert calibration.calibration_requirement_metrics.evidence_selection_accuracy == 1.0
    assert calibration.calibration_pair_metrics_without_context_gate.false_positives == 1
    assert calibration.calibration_pair_metrics.false_positives == 0


def test_threshold_f1_ties_prefer_higher_precision():
    requirements = [span(f"r{index}", f"Requirement {index}.") for index in range(1, 5)]
    evidence = [
        span("e1", "Built REST API endpoints."),
        span("e2", "Trained machine-learning models."),
        span("e3", "Deployed data pipelines."),
        span("e4", "Executed software tests."),
    ]
    scores = [0.9, 0.7, 0.7, 0.8]
    candidates = [
        SemanticCandidate(requirement, item, score, True, None)
        for requirement, item, score in zip(requirements, evidence, scores)
    ]
    calibration = calibrate_threshold(
        candidates,
        [
            RequirementGroundTruth("r1", True, ("e1",)),
            RequirementGroundTruth("r2", True, ("e2",)),
            RequirementGroundTruth("r3", False, ()),
            RequirementGroundTruth("r4", False, ()),
        ],
        [
            CandidatePairGroundTruth("r1", "e1", True),
            CandidatePairGroundTruth("r2", "e2", True),
            CandidatePairGroundTruth("r3", "e3", False),
            CandidatePairGroundTruth("r4", "e4", False),
        ],
    )
    assert calibration.selected_threshold == pytest.approx(0.9)
    assert calibration.calibration_requirement_metrics.f1 == pytest.approx(2 / 3)
    assert calibration.calibration_requirement_metrics.precision == pytest.approx(1.0)


def test_evaluation_rejects_pending_labels_without_running_embeddings(tmp_path):
    dataset = copy.deepcopy(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    dataset["schema_version"] = 1
    dataset["dataset_status"] = "draft_legacy_pending_review"
    dataset["review_status"] = "pending_human_review"
    dataset["review"] = {
        "reviewer": None,
        "reviewed_at": None,
        "notes": "Local pending-label test data.",
    }
    for requirement in dataset["requirements"]:
        requirement.pop("reviewed_labels", None)
    for pair in dataset["candidate_pairs"]:
        pair["proposed_labels"] = {
            "relevant": pair["proposed_labels"]["practical_support"],
            "rationale": "Compatibility labels for the legacy evaluator test.",
        }
        pair.pop("reviewed_labels", None)
    legacy_path = tmp_path / "legacy-pending.json"
    legacy_path.write_text(json.dumps(dataset), encoding="utf-8")
    with pytest.raises(ValueError, match="reviewed labels"):
        evaluate_dataset(legacy_path)


def test_evaluation_runner_scores_context_rejections_with_mock_encoder(tmp_path):
    dataset = copy.deepcopy(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    dataset["schema_version"] = 1
    dataset["dataset_status"] = "reviewed"
    dataset["review_status"] = "reviewed"
    dataset["review"] = {"reviewer": "test", "reviewed_at": "2026-01-01"}
    for requirement in dataset["requirements"]:
        labels = requirement["proposed_labels"]
        requirement["reviewed_labels"] = {
            "supported": labels["supported"],
            "supporting_evidence_ids": labels["supporting_evidence_ids"],
            "rationale": labels["rationale"],
        }
    for pair in dataset["candidate_pairs"]:
        pair["reviewed_labels"] = {
            "relevant": pair["proposed_labels"]["practical_support"]
        }
    reviewed_path = tmp_path / "reviewed.json"
    reviewed_path.write_text(json.dumps(dataset), encoding="utf-8")

    mapping = {
        requirement["text"]: [1.0, 0.0]
        for requirement in dataset["requirements"]
    }
    evidence_by_id = {
        item["evidence_id"]: item for item in dataset["evidence"]
    }
    for pair in dataset["candidate_pairs"]:
        evidence_item = evidence_by_id[pair["evidence_id"]]
        labels = pair["proposed_labels"]
        mapping[evidence_item["text"]] = (
            [1.0, 0.0]
            if labels["practical_support"] or not labels["context_eligible"]
            else [0.0, 1.0]
        )
    encoder = MockEncoder(mapping)
    report = evaluate_dataset(reviewed_path, encoder=encoder)
    assert encoder.encoded_batches
    assert any(
        "Interested in learning Python automation." in batch
        for batch in encoder.encoded_batches
    )
    assert report.context_rejected_candidate_count >= 2
    assert report.evidence_selection_accuracy == 1.0
    rejected_records = [
        item for item in report.candidate_records
        if not item.candidate.context_eligible
    ]
    assert rejected_records
    assert all(item.candidate.reason_code for item in rejected_records)
    assert all(item.candidate.similarity is not None for item in rejected_records)
    assert all(not item.predicted_with_context_gate for item in rejected_records)
    threshold = report.threshold_calibration.selected_threshold
    for item in report.candidate_records:
        expected_without_context = (
            item.candidate.similarity is not None
            and item.candidate.similarity >= threshold
            and _practical_evidence_strength(item.candidate.evidence.text) > 0
        )
        assert item.predicted_without_context_gate is expected_without_context
        assert item.predicted_with_context_gate is (
            expected_without_context and item.candidate.context_eligible
        )
    expected_prevented_false_positives = sum(
        item.split == "held_out"
        and not item.candidate.context_eligible
        and item.predicted_without_context_gate
        and not item.pair_relevant
        for item in report.candidate_records
    )
    assert (
        report.context_gate_false_positives_prevented
        == expected_prevented_false_positives
    )
    expected_calibration_gate_false_positives = sum(
        item.split == "calibration"
        and not item.candidate.context_eligible
        and item.predicted_without_context_gate
        and not item.pair_relevant
        for item in report.candidate_records
    )
    assert (
        report.threshold_calibration
        .calibration_pair_metrics_without_context_gate.false_positives
        == report.threshold_calibration.calibration_pair_metrics.false_positives
        + expected_calibration_gate_false_positives
    )


def test_proposed_evaluator_requires_practical_strength_for_pair_and_requirement_predictions(
    tmp_path, monkeypatch
):
    data = copy.deepcopy(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    data["dataset_status"] = "reviewed"
    data["review_status"] = "reviewed"
    data["review"] = {"reviewer": "test", "reviewed_at": "2026-01-01"}
    for requirement in data["requirements"]:
        requirement["reviewed_labels"] = copy.deepcopy(
            requirement["proposed_labels"]
        )
    for pair in data["candidate_pairs"]:
        pair["reviewed_labels"] = copy.deepcopy(pair["proposed_labels"])
    dataset_path = tmp_path / "reviewed-evaluator-gate.json"
    dataset_path.write_text(json.dumps(data), encoding="utf-8")

    target_requirement_id = "req-software-testing"
    target_evidence_id = "ev-test-plan-review"
    target_evidence_text = next(
        item["text"]
        for item in data["evidence"]
        if item["evidence_id"] == target_evidence_id
    )
    assert _practical_evidence_strength(target_evidence_text) == 0

    original_score_candidates = semantic_evaluator.score_candidates
    target_similarity = [1.0]

    def controlled_score_candidates(
        requirements,
        evidence,
        *,
        encoder=None,
        evaluation_mode=False,
        candidate_pairs=None,
    ):
        candidates = original_score_candidates(
            requirements,
            evidence,
            encoder=encoder,
            evaluation_mode=evaluation_mode,
            candidate_pairs=candidate_pairs,
        )
        if target_requirement_id not in {item.id for item in requirements}:
            return candidates
        controlled = []
        for candidate in candidates:
            is_target = (
                candidate.requirement.id == target_requirement_id
                and candidate.evidence.id == target_evidence_id
            )
            controlled.append(
                SemanticCandidate(
                    requirement=candidate.requirement,
                    evidence=candidate.evidence,
                    similarity=target_similarity[0] if is_target else 0.0,
                    context_eligible=True if is_target else candidate.context_eligible,
                    reason_code=None if is_target else candidate.reason_code,
                )
            )
        return controlled

    monkeypatch.setattr(
        semantic_evaluator, "score_candidates", controlled_score_candidates
    )
    high_score_report = evaluate_proposed_dataset(
        dataset_path, encoder=MockEncoder()
    )
    target_similarity[0] = 0.0
    low_score_report = evaluate_proposed_dataset(
        dataset_path, encoder=MockEncoder()
    )

    assert high_score_report["threshold_calibration"]["selected_threshold"] == 1.0
    assert high_score_report["held_out"]["practical_support"] == (
        low_score_report["held_out"]["practical_support"]
    )
    assert high_score_report["held_out"]["practical_support"][
        "candidate_pair_metrics"
    ]["false_positives"] == 0


def test_draft_fixture_schema_has_grouped_splits_and_unreviewed_proposals():
    data = copy.deepcopy(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    data["dataset_status"] = "draft_synthetic_pending_review"
    data["review_status"] = "pending_human_review"
    data["review"] = {
        "reviewer": None,
        "reviewed_at": None,
        "notes": "Local draft copy for schema validation.",
    }
    for requirement in data["requirements"]:
        requirement.pop("reviewed_labels", None)
    for pair in data["candidate_pairs"]:
        pair.pop("reviewed_labels", None)
    validate_dataset(data)
    assert data["dataset_status"] == "draft_synthetic_pending_review"
    assert data["review_status"] == "pending_human_review"
    assert all("proposed_labels" in item for item in data["requirements"])
    assert all("proposed_labels" in item for item in data["candidate_pairs"])
    assert all("reviewed_labels" not in item for item in data["requirements"])
    assert all("reviewed_labels" not in item for item in data["candidate_pairs"])
    by_concept = {}
    for requirement in data["requirements"]:
        previous = by_concept.setdefault(
            requirement["concept_id"], requirement["split"]
        )
        assert previous == requirement["split"]
    assert any(not item["candidate_evidence_ids"] for item in data["requirements"])
    assert dataset_summary(data)["concepts_by_split"] == {
        "calibration": 6,
        "held_out": 6,
    }


def test_pair_schema_requires_three_valid_proposed_labels():
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    labels = data["candidate_pairs"][0]["proposed_labels"]
    assert labels["semantic_relevance"] in {"high", "medium", "low", "unrelated"}
    assert isinstance(labels["context_eligible"], bool)
    assert isinstance(labels["practical_support"], bool)
    validate_dataset(data)

    for field in ("semantic_relevance", "context_eligible", "practical_support"):
        invalid = copy.deepcopy(data)
        del invalid["candidate_pairs"][0]["proposed_labels"][field]
        with pytest.raises(ValueError, match="missing"):
            validate_dataset(invalid)

    invalid = copy.deepcopy(data)
    invalid["candidate_pairs"][0]["proposed_labels"]["semantic_relevance"] = "very_high"
    with pytest.raises(ValueError, match="semantic_relevance"):
        validate_dataset(invalid)

    invalid = copy.deepcopy(data)
    invalid["candidate_pairs"][0]["proposed_labels"]["context_eligible"] = "true"
    with pytest.raises(ValueError, match="context_eligible"):
        validate_dataset(invalid)

    invalid = copy.deepcopy(data)
    invalid["candidate_pairs"][0]["proposed_labels"]["practical_support"] = 1
    with pytest.raises(ValueError, match="practical_support"):
        validate_dataset(invalid)


def test_requirement_support_labels_match_pair_practical_support():
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    positive_pair = next(
        pair for pair in data["candidate_pairs"]
        if pair["proposed_labels"]["practical_support"]
    )
    positive_pair["proposed_labels"]["practical_support"] = False
    with pytest.raises(ValueError, match="must match pair practical_support"):
        validate_dataset(data)


@pytest.mark.parametrize("group_field", ["concept_id", "paraphrase_family_id"])
def test_group_leakage_across_splits_is_rejected(group_field):
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    first = data["requirements"][0]
    other_split = next(
        item for item in data["requirements"]
        if item["split"] != first["split"]
    )
    other_split[group_field] = first[group_field]
    with pytest.raises(ValueError, match="leakage"):
        validate_dataset(data)


def test_invalid_split_assignments_and_evidence_split_mismatch_are_rejected():
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    data["requirements"][0]["split"] = "validation"
    with pytest.raises(ValueError, match="Requirement split"):
        validate_dataset(data)

    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    data["evidence"][0]["split"] = "held_out"
    with pytest.raises(ValueError, match="splits must match"):
        validate_dataset(data)


def test_high_semantic_relevance_does_not_imply_context_or_practical_support():
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    pair = next(
        pair for pair in data["candidate_pairs"]
        if pair["evidence_id"] == "ev-python-learning"
    )
    labels = pair["proposed_labels"]
    assert labels["semantic_relevance"] == "high"
    assert labels["context_eligible"] is False
    assert labels["practical_support"] is False
    validate_dataset(data)


@pytest.mark.parametrize(
    ("record_type", "label_field", "rationale_field", "value"),
    [
        ("pair", "proposed_labels", "semantic_relevance_rationale", ""),
        ("pair", "proposed_labels", "context_eligible_rationale", None),
        ("pair", "proposed_labels", "practical_support_rationale", ""),
        ("requirement", "proposed_labels", "rationale", ""),
    ],
)
def test_missing_or_invalid_label_rationales_are_rejected(
    record_type, label_field, rationale_field, value
):
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    record = (
        data["candidate_pairs"][0]
        if record_type == "pair"
        else data["requirements"][0]
    )
    if value is None:
        del record[label_field][rationale_field]
    else:
        record[label_field][rationale_field] = value
    with pytest.raises(ValueError, match="rationale"):
        validate_dataset(data)


def test_held_out_labels_do_not_influence_calibration_threshold(tmp_path):
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    data["dataset_status"] = "reviewed"
    data["review_status"] = "reviewed"
    data["review"] = {"reviewer": "test", "reviewed_at": "2026-01-01"}
    for requirement in data["requirements"]:
        requirement["reviewed_labels"] = copy.deepcopy(
            requirement["proposed_labels"]
        )
    for pair in data["candidate_pairs"]:
        pair["reviewed_labels"] = copy.deepcopy(pair["proposed_labels"])

    changed = copy.deepcopy(data)
    heldout_requirement_ids = {
        item["requirement_id"]
        for item in changed["requirements"]
        if item["split"] == "held_out"
    }
    for pair in changed["candidate_pairs"]:
        if pair["split"] == "held_out":
            pair["reviewed_labels"]["practical_support"] = False
            pair["reviewed_labels"]["practical_support_rationale"] = (
                "Changed held-out proposal for calibration isolation test."
            )
    for requirement in changed["requirements"]:
        if requirement["requirement_id"] in heldout_requirement_ids:
            requirement["reviewed_labels"]["supported"] = False
            requirement["reviewed_labels"]["supporting_evidence_ids"] = []

    paths = [tmp_path / "reviewed-a.json", tmp_path / "reviewed-b.json"]
    for path, content in zip(paths, (data, changed)):
        validate_dataset(content)
        path.write_text(json.dumps(content), encoding="utf-8")

    mapping = {
        requirement["text"]: [1.0, 0.0]
        for requirement in data["requirements"]
    }
    for index, item in enumerate(data["evidence"]):
        score = (0.95, 0.75, 0.5, 0.25)[index % 4]
        mapping[item["text"]] = [score, math.sqrt(1 - score * score)]
    first = evaluate_proposed_dataset(paths[0], encoder=MockEncoder(mapping))
    second = evaluate_proposed_dataset(paths[1], encoder=MockEncoder(mapping))
    assert set(first["held_out"]) == {
        "semantic_relevance",
        "context_eligibility",
        "practical_support",
    }
    assert first["threshold_calibration"]["selected_threshold"] == (
        second["threshold_calibration"]["selected_threshold"]
    )
    assert first["threshold_calibration"]["selection_method"] == (
        "maximum_calibration_requirement_f1_then_precision"
    )


def test_assessments_cover_requirements_without_candidates():
    requirement = span("r-empty", "Deploy containerized applications.")
    assessment = select_semantic_assessments([requirement], [], threshold=0.5)[0]
    assert assessment.classification is None
    assert assessment.evidence is None
    assert assessment.reason_code == "no_candidate_evidence"
