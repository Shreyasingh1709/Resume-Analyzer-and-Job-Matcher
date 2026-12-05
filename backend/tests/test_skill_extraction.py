from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import app
from skills import SkillEvidence, extract_skill_evidence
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


def test_extract_skill_evidence_returns_single_occurrence():
    text = "Built a personal tool using Python."
    start = text.index("Python")
    assert extract_skill_evidence(text) == [
        SkillEvidence("python", "Python", start, start + len("Python"), text, None)
    ]


def test_extract_skill_evidence_preserves_repeated_occurrences():
    text = "Python and PYTHON."
    starts = [text.index("Python"), text.index("PYTHON")]
    evidence = extract_skill_evidence(text)

    assert [item.skill_id for item in evidence] == ["python", "python"]
    assert [item.matched_alias for item in evidence] == ["Python", "PYTHON"]
    assert [(item.start, item.end) for item in evidence] == [
        (start, start + len(alias))
        for start, alias in zip(starts, ("Python", "PYTHON"))
    ]
    assert all(item.sentence == text for item in evidence)


def test_extract_skill_evidence_keeps_multiple_skills_in_one_sentence():
    text = "Built a REST API using Python."
    evidence = extract_skill_evidence(text)

    assert [(item.skill_id, item.matched_alias) for item in evidence] == [
        ("rest-api", "REST API"),
        ("python", "Python"),
    ]
    assert all(item.sentence == text for item in evidence)


def test_extract_skill_evidence_does_not_merge_related_skills():
    evidence = extract_skill_evidence("PySpark and Spark")
    assert [item.skill_id for item in evidence] == ["pyspark", "spark"]


def test_extract_skill_evidence_maps_casefold_expansion_to_original_offsets():
    text = "Straße: Python"
    start = text.index("Python")
    evidence = extract_skill_evidence(text)

    assert len(evidence) == 1
    assert evidence[0].matched_alias == "Python"
    assert (evidence[0].start, evidence[0].end) == (start, start + len("Python"))
    assert text[evidence[0].start:evidence[0].end] == evidence[0].matched_alias


def test_extract_skill_evidence_uses_the_section_for_each_occurrence():
    text = "Skills:\nPython\n\nProjects:\nBuilt with Python."
    evidence = extract_skill_evidence(text)

    assert [(item.matched_alias, item.section) for item in evidence] == [
        ("Python", "Skills"),
        ("Python", "Projects"),
    ]
    assert [item.sentence for item in evidence] == [
        "Python",
        "Built with Python.",
    ]


@pytest.mark.parametrize(
    ("heading", "expected_section"),
    [
        ("Professional Summary:", "Summary"),
        ("## TECHNICAL   SKILLS:", "Skills"),
        ("--- Academic Projects ---", "Projects"),
        ("WORK EXPERIENCE:", "Experience"),
        ("Internships", "Experience"),
        ("Education:", "Education"),
        ("Certifications", "Certifications"),
    ],
)
def test_extract_skill_evidence_detects_section_heading_variations(
    heading, expected_section
):
    evidence = extract_skill_evidence(f"{heading}\nPython")
    assert evidence[0].section == expected_section


def test_extract_skill_evidence_does_not_treat_prose_as_section_headings():
    text = (
        "Projects involve Python.\n"
        "Experience with Java is useful.\n"
        "Skills improve with TypeScript."
    )
    evidence = extract_skill_evidence(text)

    assert [item.section for item in evidence] == [None, None, None]


def test_extract_skill_evidence_does_not_treat_uppercase_prose_as_a_heading():
    evidence = extract_skill_evidence("Skills:\nPROJECTS INCLUDE PYTHON\nExperience with Java.")

    assert [item.section for item in evidence] == ["Skills", "Skills"]


def test_extract_skill_evidence_resets_section_for_marked_unknown_heading():
    evidence = extract_skill_evidence("Projects:\nPython\n# Awards\nJava")

    assert [(item.skill_id, item.section) for item in evidence] == [
        ("python", "Projects"),
        ("java", None),
    ]


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\r"])
def test_extract_skill_evidence_respects_line_sentence_boundaries(line_break):
    evidence = extract_skill_evidence(f"Python{line_break}Java")

    assert [(item.skill_id, item.sentence) for item in evidence] == [
        ("python", "Python"),
        ("java", "Java"),
    ]


def test_extract_skill_evidence_preserves_punctuation_in_sentences():
    evidence = extract_skill_evidence("Python. Java! TypeScript?")

    assert [(item.skill_id, item.sentence) for item in evidence] == [
        ("python", "Python."),
        ("java", "Java!"),
        ("typescript", "TypeScript?"),
    ]


def test_extract_skill_evidence_preserves_c_and_r_ambiguity_rules():
    assert [item.skill_id for item in extract_skill_evidence("Python and C")] == [
        "python",
        "c",
    ]
    assert [item.skill_id for item in extract_skill_evidence("Python and R")] == [
        "python",
        "r",
    ]
    assert [
        item.skill_id for item in extract_skill_evidence("C programming and R language")
    ] == ["c", "r"]
    assert [item.skill_id for item in extract_skill_evidence("Python. The C variable.")] == [
        "python",
    ]
    assert [
        item.skill_id
        for item in extract_skill_evidence("Python\nI used the R variable.")
    ] == ["python"]
    assert [
        item.skill_id for item in extract_skill_evidence("C drive, vitamin C, C++, C#")
    ] == ["cpp", "csharp"]


def test_extract_skill_evidence_handles_empty_and_unknown_text():
    assert extract_skill_evidence("") == []
    assert extract_skill_evidence("Kotlin") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Python and C", {"python", "c"}),
        ("Python. The C variable.", {"python"}),
        ("Python\nI used the R variable.", {"python"}),
        ("C++ and C#", {"cpp", "csharp"}),
        ("REST API", {"rest-api"}),
    ],
)
def test_extract_skill_ids_remains_compatible_with_evidence(text, expected):
    assert extract_skill_ids(text) == expected
    assert {item.skill_id for item in extract_skill_evidence(text)} == expected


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
        files={
            "resume": (
                "resume.txt",
                b"Developed machine learning models.",
                "text/plain",
            )
        },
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
    assert "AutoModelForTokenClassification" not in source
    assert "pipeline(" not in source
    assert "sentence-transformers" in requirements.read_text(encoding="utf-8").lower()
