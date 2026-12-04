from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import app
from skills.extract import extract_skill_ids, extract_skill_names
from skills.taxonomy import (
    ALIAS_TO_ID,
    RELATIONSHIPS,
    Relationship,
    Skill,
    build_indexes,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TensorFlow", ["TensorFlow"]),
        ("TF in production", []),
        ("computer vision", ["Computer Vision"]),
        ("See the attached CV", []),
        ("deep learning", ["Deep Learning"]),
        ("DL model", []),
        ("TypeScript", ["TypeScript"]),
        ("TS config", []),
        ("golang service", ["Go"]),
        ("go programming", ["Go"]),
        ("go to the office", []),
        ("ML engineer", ["Machine Learning"]),
        ("html page", []),
    ],
)
def test_ambiguous_abbreviations(text, expected):
    assert extract_skill_names(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("C++ and C#", ["C#", "C++"]),
        ("Node.js", ["Node.js"]),
        ("CI/CD pipeline", ["CI/CD"]),
        ("scikit-learn", ["scikit-learn"]),
        ("Objective-C", ["Objective-C"]),
    ],
)
def test_punctuation(text, expected):
    assert extract_skill_names(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("JavaScript developer", ["JavaScript"]),
        ("MySQL database", ["MySQL"]),
        ("PostgreSQL", ["PostgreSQL"]),
        ("REST API", ["REST API"]),
        ("PySpark jobs", ["PySpark"]),
        ("dockerfile and github", ["GitHub"]),
    ],
)
def test_overlapping_names(text, expected):
    assert extract_skill_names(text) == expected


def test_dockerfile_and_github_do_not_match_shorter_skills():
    names = extract_skill_names("dockerfile and github")
    assert names == ["GitHub"]
    assert "Docker" not in names
    assert "Git" not in names


def test_rest_api_span_does_not_also_emit_api():
    assert extract_skill_names("REST API") == ["REST API"]


def test_separate_api_mention_is_detected():
    assert extract_skill_names("REST API and a public API") == ["API", "REST API"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PySpark and Spark", ["PySpark", "Spark"]),
        ("ELT and ETL", ["ELT", "ETL"]),
        ("MySQL and SQL", ["MySQL", "SQL"]),
        ("Node.js and JavaScript", ["JavaScript", "Node.js"]),
        ("I used Spark", ["Spark"]),
        ("ETL pipelines", ["ETL"]),
        ("ELT pipelines", ["ELT"]),
    ],
)
def test_related_skills_mentioned_separately(text, expected):
    assert extract_skill_names(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Languages: Python, C, and Java", ["C", "Java", "Python"]),
        ("C++ developer", ["C++"]),
        ("C# developer", ["C#"]),
        ("C programming", ["C"]),
        ("vitamin C", []),
        ("Python and R", ["Python", "R"]),
        ("R language", ["R"]),
        ("C drive", []),
    ],
)
def test_short_programming_language_names(text, expected):
    assert extract_skill_names(text) == expected


def test_bare_c_requires_a_language_in_the_same_sentence():
    assert extract_skill_names("I know Python. The C drive contains my projects.") == ["Python"]
    assert extract_skill_names("I know Python. I earned a C in the course.") == ["Python"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Python\nI used the C variable in my project.", ["Python"]),
        ("Python. I used the C variable in my project.", ["Python"]),
        ("Python\r\nI used the R variable in my project.", ["Python"]),
        ("C programming\nR language", ["C", "R"]),
        ("Python and Java", ["Java", "Python"]),
    ],
)
def test_programming_language_detection_respects_sentence_boundaries(text, expected):
    assert extract_skill_names(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Python programming", ["Python"]),
        ("Scikit-learn", ["scikit-learn"]),
        ("sklearn", ["scikit-learn"]),
    ],
)
def test_normalization(text, expected):
    assert extract_skill_names(text) == expected


def test_related_skills_are_not_aliases_and_do_not_affect_scoring():
    assert ALIAS_TO_ID["pyspark"] == "pyspark"
    assert ALIAS_TO_ID["spark"] == "spark"
    assert ALIAS_TO_ID["elt"] == "elt"
    assert ALIAS_TO_ID["etl"] == "etl"
    pairs = {(item.source_id, item.target_id, item.kind) for item in RELATIONSHIPS}
    assert ("pyspark", "spark", "related") in pairs
    assert ("elt", "etl", "related") in pairs

    resume_ids = extract_skill_ids("PySpark")
    job_ids = extract_skill_ids("Spark")
    matched = resume_ids & job_ids
    score = int(len(matched) / max(len(job_ids), 1) * 100)
    assert resume_ids == {"pyspark"}
    assert job_ids == {"spark"}
    assert score == 0


def test_duplicate_alias_raises():
    skills = (
        Skill("a", "A", "ai_ml", ("shared",)),
        Skill("b", "B", "ai_ml", ("shared",)),
    )
    with pytest.raises(ValueError, match="Duplicate alias"):
        build_indexes(skills, ())


def test_duplicate_skill_id_raises():
    skills = (
        Skill("duplicate", "First", "ai_ml", ("first",)),
        Skill("duplicate", "Second", "ai_ml", ("second",)),
    )
    with pytest.raises(ValueError, match="Duplicate skill id"):
        build_indexes(skills, ())


def test_unknown_relationship_source_raises():
    skills = (Skill("known", "Known", "ai_ml", ("known",)),)
    relationships = (Relationship("unknown", "known", "related"),)
    with pytest.raises(ValueError, match="Unknown relationship source"):
        build_indexes(skills, relationships)


def test_unknown_relationship_target_raises():
    skills = (Skill("known", "Known", "ai_ml", ("known",)),)
    relationships = (Relationship("known", "unknown", "related"),)
    with pytest.raises(ValueError, match="Unknown relationship target"):
        build_indexes(skills, relationships)


def test_unsupported_relationship_kind_raises():
    skills = (Skill("known", "Known", "ai_ml", ("known",)),)
    relationships = (Relationship("known", "known", "synonym"),)
    with pytest.raises(ValueError, match="Unknown relationship kind"):
        build_indexes(skills, relationships)


def test_response_contract_and_alias_match(client):
    response = client.post(
        "/analyze_match",
        files={"resume": ("resume.txt", b"Machine Learning", "text/plain")},
        data={"job_description": "ML"},
    )
    assert response.status_code == 200
    body = response.json()
    assert list(body.keys()) == ["match_score", "extracted_skills", "suggestions"]
    assert isinstance(body["match_score"], int)
    assert isinstance(body["extracted_skills"], list)
    assert isinstance(body["suggestions"], list)
    assert body["match_score"] == 100
    assert body["extracted_skills"] == ["Machine Learning"]
    assert body["suggestions"] == []


def test_javascript_does_not_satisfy_java(client):
    response = client.post(
        "/analyze_match",
        files={"resume": ("resume.txt", b"JavaScript", "text/plain")},
        data={"job_description": "Java"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["match_score"] == 0
    assert body["extracted_skills"] == ["JavaScript"]
    assert body["suggestions"] == [
        "Add or highlight skill: Java",
        "Tailor your resume to better match the job description.",
    ]


def test_related_skills_do_not_increase_match_score(client):
    response = client.post(
        "/analyze_match",
        files={"resume": ("resume.txt", b"PySpark", "text/plain")},
        data={"job_description": "Spark"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["match_score"] == 0
    assert body["extracted_skills"] == ["PySpark"]
    assert body["suggestions"] == [
        "Add or highlight skill: Spark",
        "Tailor your resume to better match the job description.",
    ]


def test_missing_job_description_returns_400(client):
    response = client.post(
        "/analyze_match",
        files={"resume": ("resume.txt", b"Python", "text/plain")},
    )
    assert response.status_code == 400
    assert response.json() == {"error": "No job description provided."}


def test_ner_model_is_not_loaded():
    source = Path(main.__file__).read_text(encoding="utf-8")
    requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
    assert not hasattr(main, "ner")
    assert "transformers" not in source
    assert "transformers" not in requirements.read_text(encoding="utf-8").lower()
