import threading

from fastapi.testclient import TestClient
import pytest

import main
from main import app
from skills.contextual_matching import (
    EvidenceClassification,
    RequirementAssessment,
    assess_requirements,
)
from skills.extract import extract_skill_evidence, extract_skill_ids
from skills.semantic_matching import SemanticCandidate, SemanticClassification


def _assess(required_skill_ids, resume_text, support_allowlist=None):
    kwargs = {}
    if support_allowlist is not None:
        kwargs["support_allowlist"] = support_allowlist
    return assess_requirements(
        required_skill_ids,
        extract_skill_evidence(resume_text),
        resume_text,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("skill_id", "resume_text"),
    [
        ("machine-learning", "Developed a machine learning model."),
        ("python", "Developed a data preprocessing pipeline using Python."),
        ("python", "Built a data pipeline in Python."),
        ("sql", "Wrote SQL queries to analyze customer transactions."),
    ],
)
def test_practical_exact_skill_evidence_is_direct(skill_id, resume_text):
    assessment = _assess({skill_id}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.DIRECT
    assert assessment.required_skill_id == skill_id
    assert assessment.evidence
    assert assessment.supporting_skill_id == skill_id


@pytest.mark.parametrize(
    "resume_text",
    [
        "I plan to use Python.",
        "I want to build a dashboard using Python.",
        "I will use Python for data analysis.",
    ],
)
def test_future_intention_is_weak(resume_text):
    assessment = _assess({"python"}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.WEAK


def test_completed_practical_use_remains_direct_after_future_intention_guard():
    assessment = _assess(
        {"python"},
        "I developed a dashboard using Python.",
    )[0]
    assert assessment.classification is EvidenceClassification.DIRECT


def test_unrelated_future_intention_does_not_weaken_completed_use():
    assessment = _assess(
        {"python"},
        "I want a new role, but I developed a dashboard using Python.",
    )[0]
    assert assessment.classification is EvidenceClassification.DIRECT


@pytest.mark.parametrize(
    "action",
    ["analyze", "analyzed", "optimize", "optimized"],
)
def test_analyze_and_optimize_verbs_support_practical_evidence(action):
    assessment = _assess({"python"}, f"I {action} a data pipeline using Python.")[0]
    assert assessment.classification is EvidenceClassification.DIRECT


@pytest.mark.parametrize("section", ["Projects", "Experience"])
def test_practical_evidence_in_work_sections_is_direct(section):
    resume_text = f"{section}:\nDeveloped a data preprocessing pipeline using Python."
    assessment = _assess({"python"}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.DIRECT
    assert assessment.reason_code == "direct_practical_use_in_project_or_experience"
    assert assessment.evidence[0].section == section


def test_bare_skill_list_is_weak():
    resume_text = "Skills:\nPython, SQL, Machine Learning"
    assessments = _assess({"python", "sql", "machine-learning"}, resume_text)
    assert {item.classification for item in assessments} == {EvidenceClassification.WEAK}


def test_bare_project_mention_is_weak():
    assessment = _assess({"python"}, "Projects:\nPython")[0]
    assert assessment.classification is EvidenceClassification.WEAK
    assert assessment.evidence[0].section == "Projects"


@pytest.mark.parametrize(
    "section",
    ["Skills", "Summary", "Education", "Certifications"],
)
def test_non_work_section_skill_mentions_are_weak(section):
    assessment = _assess({"python"}, f"{section}:\nPython")[0]
    assert assessment.classification is EvidenceClassification.WEAK
    assert assessment.evidence[0].section == section


@pytest.mark.parametrize(
    "resume_text",
    [
        "Familiar with Python.",
        "Interested in Python.",
        "Developed an interest in Python.",
        "Created familiarity with Python.",
        "Learning Python.",
        "I know Python.",
        "I am learning to use Python.",
    ],
)
def test_familiarity_or_learning_is_weak(resume_text):
    assessment = _assess({"python"}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.WEAK


def test_exact_skill_mention_without_action_context_is_weak():
    assert _assess({"python"}, "Python")[0].classification is EvidenceClassification.WEAK


def test_action_cue_in_another_sentence_is_not_direct():
    assessment = _assess({"python"}, "Developed a dashboard. Python.")[0]
    assert assessment.classification is EvidenceClassification.WEAK


@pytest.mark.parametrize(
    "resume_text",
    [
        "Python was used to build a dashboard.",
        "A dashboard was developed using Python.",
    ],
)
def test_passive_voice_practical_evidence_is_direct(resume_text):
    assessment = _assess({"python"}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.DIRECT
    assert assessment.evidence[0].matched_alias == "Python"


@pytest.mark.parametrize(
    "resume_text",
    [
        "A dashboard will be built using Python.",
        "A dashboard is planned to be built using Python.",
        "Python will be used to build a dashboard.",
        "Python is planned to be used to build a dashboard.",
    ],
)
def test_future_passive_practical_intentions_are_weak(resume_text):
    assessment = _assess({"python"}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.WEAK


@pytest.mark.parametrize(
    "resume_text",
    [
        "Developed a dashboard; Python.",
        "Python, but built a dashboard.",
        "Python and a dashboard were developed.",
    ],
)
def test_action_cue_in_an_unrelated_clause_is_not_direct(resume_text):
    assessment = _assess({"python"}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.WEAK


def test_approved_directed_relationship_with_practical_evidence_is_related():
    assessment = _assess(
        {"spark"},
        "Developed a data pipeline using PySpark.",
        {("pyspark", "spark")},
    )[0]
    assert assessment.classification is EvidenceClassification.RELATED
    assert assessment.supporting_skill_id == "pyspark"
    assert assessment.evidence[0].skill_id == "pyspark"


def test_related_assessment_returns_only_practical_supporting_evidence():
    resume_text = "Skills:\nPySpark\nProjects:\nDeveloped a data pipeline using PySpark."
    assessment = _assess(
        {"spark"},
        resume_text,
        {("pyspark", "spark")},
    )[0]
    assert assessment.classification is EvidenceClassification.RELATED
    assert len(assessment.evidence) == 1
    assert assessment.evidence[0].section == "Projects"


def test_related_evidence_matches_selected_supporting_skill():
    resume_text = "Developed queries using MySQL. Developed queries using PostgreSQL."
    assessment = _assess(
        {"sql"},
        resume_text,
        {("mysql", "sql"), ("postgresql", "sql")},
    )[0]
    assert assessment.supporting_skill_id == "mysql"
    assert assessment.evidence
    assert all(
        evidence.skill_id == assessment.supporting_skill_id
        for evidence in assessment.evidence
    )


def test_related_relationship_is_not_used_in_reverse():
    assessment = _assess(
        {"pyspark"},
        "Developed Spark jobs using Python.",
        {("pyspark", "spark")},
    )[0]
    assert assessment.classification is EvidenceClassification.MISSING


def test_taxonomy_relationship_without_allowlist_is_not_related():
    assessment = _assess(
        {"spark"},
        "Developed a data pipeline using PySpark.",
    )[0]
    assert assessment.classification is EvidenceClassification.MISSING


def test_related_skill_in_skills_section_is_not_related():
    assessment = _assess(
        {"spark"},
        "Skills:\nPySpark",
        {("pyspark", "spark")},
    )[0]
    assert assessment.classification is EvidenceClassification.MISSING


def test_unrelated_skill_cannot_support_a_requirement():
    assessment = _assess(
        {"machine-learning"},
        "Developed a data preprocessing pipeline using Python.",
    )[0]
    assert assessment.classification is EvidenceClassification.MISSING


def test_no_evidence_is_missing():
    assessment = _assess({"python"}, "Kotlin")[0]
    assert assessment.classification is EvidenceClassification.MISSING
    assert assessment.evidence == ()
    assert assessment.supporting_skill_id is None


def test_direct_assessment_returns_only_practical_occurrences():
    resume_text = "Skills:\nPython\nProjects:\nDeveloped a pipeline using Python."
    assessment = _assess({"python"}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.DIRECT
    assert len(assessment.evidence) == 1
    assert assessment.evidence[0].section == "Projects"


def test_repeated_mention_returns_only_practical_python_evidence():
    resume_text = "Python is familiar to me, but I developed a dashboard using Python."
    assessment = _assess({"python"}, resume_text)[0]
    assert assessment.classification is EvidenceClassification.DIRECT
    assert len(assessment.evidence) == 1
    assert assessment.evidence[0].start == resume_text.rfind("Python")
    assert assessment.evidence[0].end == resume_text.rfind("Python") + len("Python")


def test_duplicate_requirements_are_assessed_once():
    assessments = _assess(["python", "python"], "Python")
    assert len(assessments) == 1
    assert assessments[0].required_skill_id == "python"


def test_empty_requirements_return_no_assessments():
    assert _assess([], "Python") == []


def test_empty_resume_evidence_is_missing():
    assessment = _assess({"python"}, "")[0]
    assert assessment.classification is EvidenceClassification.MISSING


def test_related_relationships_are_not_traversed_transitively():
    assessment = _assess(
        {"sql"},
        "Developed a data pipeline using PySpark.",
        {("pyspark", "spark")},
    )[0]
    assert assessment.classification is EvidenceClassification.MISSING


def test_assessment_order_is_deterministic():
    assessments = _assess(
        {"sql", "python", "machine-learning"},
        "Python, SQL, Machine Learning",
    )
    assert [item.required_skill_id for item in assessments] == [
        "machine-learning",
        "python",
        "sql",
    ]


def test_support_allowlist_rejects_non_taxonomy_relationships():
    with pytest.raises(ValueError, match="unknown relationships"):
        _assess({"python"}, "Python", {("python", "machine-learning")})


def test_assessment_model_is_immutable():
    assessment = _assess({"python"}, "Python")[0]
    assert isinstance(assessment, RequirementAssessment)
    with pytest.raises(AttributeError):
        assessment.classification = EvidenceClassification.DIRECT


def test_api_response_contract_uses_contextual_coverage():
    with TestClient(app) as client:
        response = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    b"Developed machine learning models.",
                    "text/plain",
                )
            },
            data={"job_description": "Machine Learning"},
        )

    assert response.status_code == 200
    body = response.json()
    assert list(body) == ["match_score", "extracted_skills", "suggestions"]
    assert isinstance(body["match_score"], int)
    assert isinstance(body["extracted_skills"], list)
    assert isinstance(body["suggestions"], list)
    assert body["match_score"] == 100
    assert body["extracted_skills"] == ["Machine Learning"]
    assert body["suggestions"] == []


def test_resume_evidence_is_opt_in_request_scoped_and_not_logged(caplog):
    private_marker = "PRIVATE_RESUME_SENTINEL"
    resume_text = (
        f"{private_marker}: Developed a data preprocessing pipeline using Python."
    )
    unrelated_resume = "Built a database using SQL."

    with TestClient(app) as client:
        default_response = client.post(
            "/analyze_match",
            files={"resume": ("resume.txt", resume_text.encode(), "text/plain")},
            data={"job_description": "Python"},
        )
        explainable_response = client.post(
            "/analyze_match",
            files={"resume": ("resume.txt", resume_text.encode(), "text/plain")},
            data={
                "job_description": "Python",
                "explainable_scoring": "true",
            },
        )
        unrelated_response = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "other-resume.txt",
                    unrelated_resume.encode(),
                    "text/plain",
                )
            },
            data={"job_description": "SQL"},
        )

    assert default_response.status_code == 200
    assert list(default_response.json()) == [
        "match_score",
        "extracted_skills",
        "suggestions",
    ]
    assert private_marker not in default_response.text
    explainable_body = explainable_response.json()
    assert private_marker in explainable_body["requirement_assessments"][0][
        "evidence"
    ][0]["context"]
    assert private_marker not in unrelated_response.text
    assert private_marker not in caplog.text


def test_semantic_assessments_are_opt_in_and_do_not_change_contextual_score(
    monkeypatch,
):
    scoring_thread_ids = []
    route_thread_ids = []
    original_assess_requirements = main.assess_requirements

    def capture_route_thread(*args, **kwargs):
        route_thread_ids.append(threading.get_ident())
        return original_assess_requirements(*args, **kwargs)

    def fake_score_candidates(requirements, evidence):
        scoring_thread_ids.append(threading.get_ident())
        return [
            SemanticCandidate(requirement, evidence[0], 0.9, True, None)
            for requirement in requirements
        ]

    monkeypatch.setattr(main, "score_candidates", fake_score_candidates)
    monkeypatch.setattr(main, "assess_requirements", capture_route_thread)
    with TestClient(app) as client:
        response = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    b"Built REST endpoints with FastAPI.",
                    "text/plain",
                )
            },
            data={
                "job_description": "Build and maintain REST APIs for backend services.",
                "semantic_matching": "true",
                "explainable_scoring": "true",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert {
        "match_score",
        "extracted_skills",
        "suggestions",
    }.issubset(body)
    assert body["match_score"] == 0
    assert body["explainable_score"] == 100
    assert body["supported_requirements"] == 1
    assert body["total_requirements"] == 1
    assert body["requirement_assessments"][0]["support_source"] == "semantic"
    assert body["semantic_assessments"] == [
        {
            "requirement_id": "rest-api:0",
            "skill_id": "rest-api",
            "requirement": "Build and maintain REST APIs for backend services.",
            "classification": SemanticClassification.SEMANTIC.value,
            "similarity": 0.9,
            "reason_code": "semantic_similarity_with_practical_evidence",
            "evidence": {
                "text": "Built REST endpoints with FastAPI.",
                "start": 0,
                "end": len("Built REST endpoints with FastAPI."),
            },
        }
    ]
    assert scoring_thread_ids[0] != route_thread_ids[0]


def test_explainable_score_reports_contextual_support_and_original_offsets():
    resume_text = "Developed a data preprocessing pipeline using Python."
    skill_start = resume_text.index("Python")
    with TestClient(app) as client:
        response = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    resume_text.encode("utf-8"),
                    "text/plain",
                )
            },
            data={
                "job_description": "Python and SQL",
                "explainable_scoring": "true",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["match_score"] == 50
    assert body["explainable_score"] == 50
    assert body["supported_requirements"] == 1
    assert body["total_requirements"] == 2
    assert body["requirement_assessments"] == [
        {
            "skill_id": "python",
            "skill": "Python",
            "classification": "direct",
            "support_source": "contextual",
            "reason_code": "direct_practical_use_in_context",
            "semantic_similarity": None,
            "evidence": [
                {
                    "text": "Python",
                    "start": skill_start,
                    "end": skill_start + len("Python"),
                    "context": resume_text,
                    "source": "contextual",
                    "skill_id": "python",
                    "section": None,
                }
            ],
        },
        {
            "skill_id": "sql",
            "skill": "SQL",
            "classification": "missing",
            "support_source": None,
            "reason_code": "no_direct_or_approved_related_evidence",
            "semantic_similarity": None,
            "evidence": [],
        },
    ]


def test_semantic_model_failure_is_reported_without_fallback(monkeypatch):
    def fail_to_load_model(requirements, evidence):
        raise RuntimeError("model load failed")

    monkeypatch.setattr(main, "score_candidates", fail_to_load_model)
    with TestClient(app) as client:
        response = client.post(
            "/analyze_match",
            files={"resume": ("resume.txt", b"Built REST endpoints.", "text/plain")},
            data={
                "job_description": "Build REST APIs.",
                "semantic_matching": "true",
            },
        )

    assert response.status_code == 503
    assert response.json() == {
        "error": "Semantic matching unavailable: model load failed"
    }


def test_api_distinguishes_weak_and_missing_suggestions():
    with TestClient(app) as client:
        response = client.post(
            "/analyze_match",
            files={"resume": ("resume.txt", b"Python", "text/plain")},
            data={"job_description": "Python and SQL"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["match_score"] == 0
    assert body["suggestions"] == [
        "Add practical evidence for skill: Python",
        "Add or highlight skill: SQL",
        "Tailor your resume to better match the job description.",
    ]


def test_api_score_counts_only_supported_requirements():
    with TestClient(app) as client:
        response = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    b"Developed machine learning models. Python",
                    "text/plain",
                )
            },
            data={"job_description": "Machine Learning and Python"},
        )

    assert response.status_code == 200
    assert response.json()["match_score"] == 50


def test_missing_job_description_error_contract_is_unchanged():
    with TestClient(app) as client:
        response = client.post(
            "/analyze_match",
            files={"resume": ("resume.txt", b"Python", "text/plain")},
        )

    assert response.status_code == 400
    assert response.json() == {"error": "No job description provided."}


@pytest.mark.parametrize(
    ("filename", "content", "media_type"),
    [
        ("resume.txt", b"\xff\xfe", "text/plain"),
        ("resume.pdf", b"not a valid PDF", "application/pdf"),
    ],
)
def test_invalid_uploaded_documents_return_safe_client_error(
    filename,
    content,
    media_type,
):
    with TestClient(app) as client:
        response = client.post(
            "/analyze_match",
            files={"resume": (filename, content, media_type)},
            data={"job_description": "Python"},
        )

    assert response.status_code == 400
    assert response.json() == {
        "error": "Uploaded document must be a valid PDF or UTF-8 text file."
    }
    assert "traceback" not in response.text.casefold()
    assert "pdfminer" not in response.text.casefold()


def test_root_endpoint_is_unchanged():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "Resume Analyzer & Job Matcher API"}


def test_requirements_can_be_derived_from_canonical_skill_ids():
    requirements = extract_skill_ids("Python and SQL")
    assessments = _assess(requirements, "Python and SQL")
    assert [item.required_skill_id for item in assessments] == ["python", "sql"]
