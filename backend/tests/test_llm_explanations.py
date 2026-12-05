import json
import threading
from urllib.error import HTTPError, URLError

from fastapi.testclient import TestClient
import pytest

import main
import skills.llm_explanations as llm_explanations
from skills.explainable_scoring import EvidenceReference, RequirementScore
from skills.llm_explanations import (
    GeminiProviderError,
    MissingGeminiAPIKeyError,
    explain_requirements,
)


def _supported_requirement(
    context: str = "Developed a data pipeline using Python.",
) -> RequirementScore:
    start = context.index("Python")
    return RequirementScore(
        skill_id="python",
        classification="direct",
        support_source="contextual",
        reason_code="direct_practical_use_in_context",
        evidence=(
            EvidenceReference(
                text="Python",
                start=start,
                end=start + len("Python"),
                context=context,
                source="contextual",
                skill_id="python",
                section="Projects",
                evidence_id=f"contextual:python:{start}:{start + len('Python')}",
            ),
        ),
        semantic_similarity=None,
    )


def _semantic_requirement(context: str) -> RequirementScore:
    return RequirementScore(
        skill_id="python",
        classification="semantic",
        support_source="semantic",
        reason_code="semantic_similarity_with_practical_evidence",
        evidence=(
            EvidenceReference(
                text=context,
                start=0,
                end=len(context),
                context=context,
                source="semantic",
                skill_id=None,
                section=None,
                evidence_id="shared-semantic-evidence",
            ),
        ),
        semantic_similarity=0.9,
    )


def _contextual_evidence(
    context: str,
    evidence_id: str,
    *,
    skill_id: str = "python",
) -> EvidenceReference:
    alias = {"python": "Python", "sql": "SQL"}[skill_id]
    start = context.index(alias)
    return EvidenceReference(
        text=alias,
        start=start,
        end=start + len(alias),
        context=context,
        source="contextual",
        skill_id=skill_id,
        section="Projects",
        evidence_id=evidence_id,
    )


def _supported_with_evidence(
    evidence: tuple[EvidenceReference, ...],
    *,
    skill_id: str = "python",
    source: str = "contextual",
) -> RequirementScore:
    return RequirementScore(
        skill_id=skill_id,
        classification="semantic" if source == "semantic" else "direct",
        support_source=source,
        reason_code="accepted_practical_evidence",
        evidence=evidence,
        semantic_similarity=0.9 if source == "semantic" else None,
    )


class _FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def _provider_response(selection: dict) -> dict:
    return {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": json.dumps({"selections": [selection]})}]
                }
            }
        ]
    }


def test_gemini_selects_only_verifiable_evidence_and_server_renders_explanation(
    monkeypatch,
):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    captured_requests = []
    captured_timeouts = []

    def fake_urlopen(request, timeout):
        captured_requests.append(request)
        captured_timeouts.append(timeout)
        return _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Developed a data pipeline using Python.",
                }
            )
        )

    monkeypatch.setattr("skills.llm_explanations.urlopen", fake_urlopen)
    result = explain_requirements([_supported_requirement()])

    assert result[0].source == "gemini_selected_evidence"
    assert result[0].evidence_quote == "Developed a data pipeline using Python."
    assert result[0].evidence_ref == "python-0"
    assert result[0].explanation.endswith(
        '"Developed a data pipeline using Python.".'
    )
    request = captured_requests[0]
    request_body = json.loads(request.data.decode("utf-8"))
    prompt = request_body["contents"][0]["parts"][0]["text"]
    assert "Developed a data pipeline using Python." in prompt
    assert "Full resume" not in prompt
    assert request.get_header("X-goog-api-key") == "not-a-real-key"
    assert captured_timeouts == [20]


def test_missing_api_key_is_explicit_and_no_provider_call_occurs(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(MissingGeminiAPIKeyError, match="GEMINI_API_KEY"):
        explain_requirements([_supported_requirement()])


def test_unsupported_requirements_use_grounded_deterministic_explanations(
    monkeypatch,
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    weak = RequirementScore(
        skill_id="python",
        classification="weak",
        support_source=None,
        reason_code="exact_skill_mentioned_without_practical_context",
        evidence=(
            EvidenceReference(
                text="Python",
                start=0,
                end=6,
                context="Familiar with Python.",
                source="contextual",
                skill_id="python",
                section=None,
            ),
        ),
        semantic_similarity=None,
    )

    result = explain_requirements([weak])

    assert result[0].source == "deterministic"
    assert "not accepted as practical support" in result[0].explanation
    assert '"Familiar with Python."' in result[0].explanation


def test_unverifiable_quote_falls_back_to_deterministic_explanation(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        "skills.llm_explanations.urlopen",
        lambda request, timeout: _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Led a team of Python experts.",
                }
            )
        ),
    )

    result = explain_requirements([_supported_requirement()])

    assert result[0].source == "deterministic"
    assert result[0].evidence_ref is None
    assert result[0].evidence_quote is None
    assert "no Gemini evidence quote was used" in result[0].explanation


@pytest.mark.parametrize(
    ("requirement", "weak_quote"),
    [
        (_supported_requirement(), "Python"),
        (_semantic_requirement("Deployed FastAPI microservices using Python."), "FastAPI"),
    ],
)
def test_alias_only_quotes_fall_back_without_claims(
    monkeypatch,
    requirement,
    weak_quote,
):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        "skills.llm_explanations.urlopen",
        lambda request, timeout: _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": weak_quote,
                }
            )
        ),
    )

    result = explain_requirements([requirement])

    assert result[0].source == "deterministic"
    assert result[0].evidence_ref is None
    assert result[0].evidence_quote is None
    assert requirement.classification in result[0].explanation


def test_contextual_quote_must_keep_the_matched_skill_text(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    requirement = _supported_requirement(
        "Developed a data pipeline using Python and SQL."
    )
    monkeypatch.setattr(
        "skills.llm_explanations.urlopen",
        lambda request, timeout: _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Developed a data pipeline",
                }
            )
        ),
    )

    result = explain_requirements([requirement])

    assert result[0].source == "deterministic"
    assert result[0].evidence_quote is None


def test_gemini_receives_only_bounded_evidence_clauses(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    context = (
        "UNRELATED-PRIVATE-BEFORE. "
        "Developed a data pipeline using Python with "
        + "routine work details " * 40
        + ". UNRELATED-PRIVATE-AFTER."
    )
    captured_prompts = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        prompt = body["contents"][0]["parts"][0]["text"]
        captured_prompts.append(prompt)
        return _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Developed a data pipeline using Python",
                }
            )
        )

    monkeypatch.setattr("skills.llm_explanations.urlopen", fake_urlopen)
    result = explain_requirements([_supported_requirement(context)])

    transmitted = json.loads(captured_prompts[0].splitlines()[-1])
    record = transmitted["requirements"][0]
    evidence = transmitted["evidence"][0]
    snippet = evidence["text"]
    assert len(snippet) <= 240
    assert "Developed a data pipeline using Python" in snippet
    assert set(record) == {
        "skill_id",
        "skill",
        "classification",
        "support_source",
        "reason_code",
        "evidence_refs",
    }
    assert set(evidence) == {
        "reference",
        "evidence_id",
        "text",
        "source",
        "truncated",
    }
    assert record["evidence_refs"] == [evidence["reference"]]
    assert evidence["evidence_id"] == (
        f"contextual:python:{context.index('Python')}:{context.index('Python') + 6}"
    )
    assert evidence["source"] == "contextual"
    assert evidence["truncated"] is True
    assert "matched_skill_text" not in captured_prompts[0]
    assert "UNRELATED-PRIVATE-BEFORE" not in captured_prompts[0]
    assert "UNRELATED-PRIVATE-AFTER" not in captured_prompts[0]
    assert result[0].source == "gemini_selected_evidence"


def test_only_the_eligible_clause_is_selected_for_transmission(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    context = (
        "Developed a data pipeline using Python; "
        "unrelated private notes about another project."
    )
    captured_payloads = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        prompt = body["contents"][0]["parts"][0]["text"]
        payload = json.loads(prompt.splitlines()[-1])
        captured_payloads.append(payload)
        return _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Developed a data pipeline using Python",
                }
            )
        )

    monkeypatch.setattr("skills.llm_explanations.urlopen", fake_urlopen)
    result = explain_requirements([_supported_requirement(context)])

    assert result[0].source == "gemini_selected_evidence"
    assert len(captured_payloads[0]["evidence"]) == 1
    assert captured_payloads[0]["evidence"][0]["text"] == (
        "Developed a data pipeline using Python"
    )
    assert "unrelated private notes" not in json.dumps(captured_payloads[0])


def test_short_resume_may_be_fully_represented_by_its_selected_snippet(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    short_resume = "Developed a data pipeline using Python."
    captured_payloads = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        prompt = body["contents"][0]["parts"][0]["text"]
        payload = json.loads(prompt.splitlines()[-1])
        captured_payloads.append(payload)
        return _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": short_resume,
                }
            )
        )

    monkeypatch.setattr("skills.llm_explanations.urlopen", fake_urlopen)
    result = explain_requirements([_supported_requirement(short_resume)])

    assert result[0].source == "gemini_selected_evidence"
    assert captured_payloads[0]["evidence"][0]["text"] == short_resume


def test_payload_enforces_aggregate_character_limit_and_records_omissions(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        llm_explanations,
        "MAX_EVIDENCE_SNIPPETS_PER_REQUEST",
        10,
    )
    monkeypatch.setattr(
        llm_explanations,
        "MAX_AGGREGATE_EVIDENCE_CHARS",
        90,
    )
    evidence = tuple(
        _contextual_evidence(text, f"ev-{index}")
        for index, text in enumerate(
            (
                "Built a data pipeline using Python.",
                "Built a reporting workflow using Python.",
                "Built a machine-learning model using Python.",
            )
        )
    )

    requirement = _supported_with_evidence(evidence)
    prepared = llm_explanations._prepare_evidence_payload([requirement])

    assert prepared.aggregate_evidence_characters == sum(
        len(item["text"]) for item in prepared.evidence
    )
    assert prepared.aggregate_evidence_characters <= 90
    assert all(len(item["text"]) <= 240 for item in prepared.evidence)
    assert prepared.omitted_evidence
    assert all(reason == "aggregate_character_limit" for _, reason in prepared.omitted_evidence)
    assert {evidence_id for evidence_id, _ in prepared.omitted_evidence} == {"ev-2"}

    captured_payloads = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        prompt = body["contents"][0]["parts"][0]["text"]
        payload = json.loads(prompt.splitlines()[-1])
        captured_payloads.append(payload)
        first_requirement = payload["requirements"][0]
        first_reference = first_requirement["evidence_refs"][0]
        first_evidence = next(
            item
            for item in payload["evidence"]
            if item["reference"] == first_reference
        )
        return _FakeResponse(
            _provider_response(
                {
                    "skill_id": first_requirement["skill_id"],
                    "evidence_ref": first_reference,
                    "quote": first_evidence["text"],
                }
            )
        )

    monkeypatch.setattr("skills.llm_explanations.urlopen", fake_urlopen)
    result = explain_requirements([requirement])
    transmitted_evidence = captured_payloads[0]["evidence"]
    assert len(transmitted_evidence) <= 10
    assert sum(len(item["text"]) for item in transmitted_evidence) <= 90
    assert all(len(item["text"]) <= 240 for item in transmitted_evidence)
    assert all(item["evidence_id"] != "ev-2" for item in transmitted_evidence)
    assert result[0].source == "gemini_selected_evidence"


def test_payload_enforces_snippet_count_limit_and_prefers_stronger_evidence(monkeypatch):
    monkeypatch.setattr(
        llm_explanations,
        "MAX_EVIDENCE_SNIPPETS_PER_REQUEST",
        1,
    )
    monkeypatch.setattr(
        llm_explanations,
        "MAX_AGGREGATE_EVIDENCE_CHARS",
        1000,
    )
    evidence = (
        _contextual_evidence(
            "Built a data pipeline using Python.",
            "ev-weaker",
        ),
        _contextual_evidence(
            "Tested the data pipeline using Python.",
            "ev-stronger",
        ),
        _contextual_evidence(
            "Developed the data pipeline using Python.",
            "ev-also-weaker",
        ),
    )
    requirement = _supported_with_evidence(evidence)

    first = llm_explanations._prepare_evidence_payload([requirement])
    second = llm_explanations._prepare_evidence_payload([requirement])

    assert first == second
    assert len(first.evidence) == 1
    assert first.evidence[0]["evidence_id"] == "ev-stronger"
    assert len(first.omitted_evidence) == 2
    assert {item[0] for item in first.omitted_evidence} == {
        "ev-weaker",
        "ev-also-weaker",
    }


def test_truncated_text_not_its_full_clause_determines_evidence_strength(monkeypatch):
    monkeypatch.setattr(
        llm_explanations,
        "MAX_EVIDENCE_SNIPPETS_PER_REQUEST",
        1,
    )
    monkeypatch.setattr(
        llm_explanations,
        "MAX_AGGREGATE_EVIDENCE_CHARS",
        1000,
    )
    long_context = (
        "Python "
        + "routine details " * 25
        + "Deployed a backend service."
    )
    truncated_evidence = _contextual_evidence(long_context, "ev-truncated")
    practical_evidence = _contextual_evidence(
        "Built a service using Python.",
        "ev-visible-practical",
    )
    requirement = _supported_with_evidence(
        (truncated_evidence, practical_evidence)
    )

    snippet, truncated = llm_explanations._bounded_evidence_snippet(
        "python",
        truncated_evidence,
    )
    prepared = llm_explanations._prepare_evidence_payload([requirement])

    assert truncated is True
    assert len(snippet) <= 240
    assert "Python" in snippet
    assert "Deployed a backend service" not in snippet
    assert llm_explanations._practical_evidence_strength(long_context) == 2
    assert llm_explanations._practical_evidence_strength(snippet) == 0
    assert [item["evidence_id"] for item in prepared.evidence] == [
        "ev-visible-practical"
    ]


def test_long_snippet_window_preserves_practical_context_when_possible():
    context = (
        "Deployed a backend service "
        + "routine details " * 10
        + "using Python"
        + " routine details " * 30
        + "."
    )
    evidence = _contextual_evidence(context, "ev-windowed")

    snippet, truncated = llm_explanations._bounded_evidence_snippet(
        "python",
        evidence,
    )

    assert truncated is True
    assert len(snippet) <= 240
    assert "Deployed a backend service" in snippet
    assert "Python" in snippet
    assert llm_explanations._practical_evidence_strength(snippet) == 2


def test_payload_ties_use_requirement_order_then_evidence_id(monkeypatch):
    monkeypatch.setattr(
        llm_explanations,
        "MAX_EVIDENCE_SNIPPETS_PER_REQUEST",
        1,
    )
    monkeypatch.setattr(
        llm_explanations,
        "MAX_AGGREGATE_EVIDENCE_CHARS",
        1000,
    )
    later_requirement = _supported_with_evidence(
        (_contextual_evidence("Built a service using SQL.", "ev-a-sql", skill_id="sql"),),
        skill_id="sql",
    )
    earlier_requirement = _supported_with_evidence(
        (
            _contextual_evidence("Built a data pipeline using Python.", "ev-z-python"),
            _contextual_evidence("Built a reporting workflow using Python.", "ev-b-python"),
        ),
    )

    prepared = llm_explanations._prepare_evidence_payload(
        [earlier_requirement, later_requirement]
    )

    assert [item["evidence_id"] for item in prepared.evidence] == ["ev-b-python"]


def test_exact_contextual_relevance_breaks_equal_strength_ties(monkeypatch):
    monkeypatch.setattr(
        llm_explanations,
        "MAX_EVIDENCE_SNIPPETS_PER_REQUEST",
        1,
    )
    semantic = EvidenceReference(
        text="Built a data pipeline using Python.",
        start=0,
        end=len("Built a data pipeline using Python."),
        context="Built a data pipeline using Python.",
        source="semantic",
        skill_id=None,
        section=None,
        evidence_id="a-semantic",
    )
    contextual = _contextual_evidence(
        "Built a data pipeline using Python.",
        "z-contextual",
    )

    prepared = llm_explanations._prepare_evidence_payload(
        [_supported_with_evidence((semantic, contextual))]
    )

    assert prepared.evidence[0]["evidence_id"] == "z-contextual"


def test_identical_evidence_id_is_sent_once_and_referenced_for_each_skill():
    shared = EvidenceReference(
        text="Built a data pipeline using Python and SQL.",
        start=0,
        end=len("Built a data pipeline using Python and SQL."),
        context="Built a data pipeline using Python and SQL.",
        source="semantic",
        skill_id=None,
        section=None,
        evidence_id="shared-span-0",
    )
    requirements = [
        _supported_with_evidence((shared,), skill_id="python", source="semantic"),
        _supported_with_evidence((shared,), skill_id="sql", source="semantic"),
    ]

    prepared = llm_explanations._prepare_evidence_payload(requirements)

    assert len(prepared.evidence) == 1
    reference = prepared.evidence[0]["reference"]
    assert prepared.evidence[0]["evidence_id"] == "shared-span-0"
    assert prepared.evidence[0]["source"] == "semantic"
    assert all(item["evidence_refs"] == [reference] for item in prepared.requirements)


def test_omitted_evidence_cannot_be_selected_and_falls_back_safely(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        llm_explanations,
        "MAX_EVIDENCE_SNIPPETS_PER_REQUEST",
        1,
    )
    monkeypatch.setattr(
        llm_explanations,
        "MAX_AGGREGATE_EVIDENCE_CHARS",
        1000,
    )
    requirement = _supported_with_evidence(
        (
            _contextual_evidence("Built a data pipeline using Python.", "ev-omitted"),
            _contextual_evidence("Tested the data pipeline using Python.", "ev-sent"),
        )
    )
    captured_payloads = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        prompt = body["contents"][0]["parts"][0]["text"]
        payload = json.loads(prompt.splitlines()[-1])
        captured_payloads.append(payload)
        return _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Built a data pipeline using Python.",
                }
            )
        )

    monkeypatch.setattr("skills.llm_explanations.urlopen", fake_urlopen)
    prepared = llm_explanations._prepare_evidence_payload([requirement])
    result = explain_requirements([requirement])

    assert prepared.omitted_evidence == (("ev-omitted", "snippet_count_limit"),)
    assert [item["evidence_id"] for item in captured_payloads[0]["evidence"]] == [
        "ev-sent"
    ]
    assert "ev-omitted" not in json.dumps(captured_payloads[0])
    assert captured_payloads[0]["requirements"][0]["evidence_refs"] == ["python-1"]
    assert result[0].source == "deterministic"
    assert result[0].evidence_quote is None


def test_all_omitted_evidence_uses_deterministic_fallback_without_provider_call(
    monkeypatch,
):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        llm_explanations,
        "MAX_EVIDENCE_SNIPPETS_PER_REQUEST",
        0,
    )

    def provider_must_not_be_called(request, timeout):
        raise AssertionError("Gemini must not receive an empty evidence request")

    monkeypatch.setattr(
        "skills.llm_explanations.urlopen",
        provider_must_not_be_called,
    )

    result = explain_requirements([_supported_requirement()])

    assert result[0].source == "deterministic"
    assert result[0].evidence_ref is None
    assert result[0].evidence_quote is None


def test_malformed_model_json_falls_back_to_deterministic_explanation(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        "skills.llm_explanations.urlopen",
        lambda request, timeout: _FakeResponse(
            {"candidates": [{"content": {"parts": [{"text": "{not-json"}]}}]}
        ),
    )

    result = explain_requirements([_supported_requirement()])

    assert result[0].source == "deterministic"
    assert result[0].evidence_ref is None
    assert result[0].evidence_quote is None
    assert "no Gemini evidence quote was used" in result[0].explanation


def test_provider_connection_failure_is_reported(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")

    def offline(request, timeout):
        raise URLError("offline")

    monkeypatch.setattr("skills.llm_explanations.urlopen", offline)

    with pytest.raises(GeminiProviderError, match="offline"):
        explain_requirements([_supported_requirement()])


def test_provider_rate_limit_is_explicit(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")

    def rate_limited(request, timeout):
        raise HTTPError(request.full_url, 429, "rate limited", {}, None)

    monkeypatch.setattr("skills.llm_explanations.urlopen", rate_limited)

    with pytest.raises(GeminiProviderError, match="rate limit"):
        explain_requirements([_supported_requirement()])


def test_api_returns_missing_key_error_without_changing_deterministic_status(
    monkeypatch,
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with TestClient(main.app) as client:
        response = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    (
                        "Unrelated note: KEEP-PRIVATE. "
                        "Developed a data preprocessing pipeline using Python."
                    ).encode("utf-8"),
                    "text/plain",
                )
            },
            data={
                "job_description": "Python",
                "llm_explanations": "true",
            },
        )

    assert response.status_code == 503
    assert response.json() == {
        "error": "Set GEMINI_API_KEY to enable Gemini explanations."
    }


def test_gemini_is_not_called_without_explicit_opt_in(monkeypatch):
    def provider_must_not_be_called(requirements):
        raise AssertionError("Gemini must remain opt-in")

    monkeypatch.setattr(main, "explain_requirements", provider_must_not_be_called)
    with TestClient(main.app) as client:
        default = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    b"Developed a data pipeline using Python.",
                    "text/plain",
                )
            },
            data={"job_description": "Python"},
        )
        explainable_only = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    b"Developed a data pipeline using Python.",
                    "text/plain",
                )
            },
            data={
                "job_description": "Python",
                "explainable_scoring": "true",
            },
        )

    assert default.status_code == explainable_only.status_code == 200
    assert "llm_explanations" not in default.json()
    assert "llm_explanations" not in explainable_only.json()


def test_api_llm_opt_in_preserves_score_and_only_sends_selected_evidence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    captured_prompt = []
    provider_thread_ids = []
    route_thread_ids = []
    original_assess_requirements = main.assess_requirements

    def capture_route_thread(*args, **kwargs):
        route_thread_ids.append(threading.get_ident())
        return original_assess_requirements(*args, **kwargs)

    monkeypatch.setattr(main, "assess_requirements", capture_route_thread)

    def fake_urlopen(request, timeout):
        provider_thread_ids.append(threading.get_ident())
        body = json.loads(request.data.decode("utf-8"))
        captured_prompt.append(body["contents"][0]["parts"][0]["text"])
        return _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Developed a data preprocessing pipeline using Python.",
                }
            )
        )

    monkeypatch.setattr("skills.llm_explanations.urlopen", fake_urlopen)
    with TestClient(main.app) as client:
        response = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    (
                        "Unrelated note: KEEP-PRIVATE. "
                        "Developed a data preprocessing pipeline using Python."
                    ).encode("utf-8"),
                    "text/plain",
                )
            },
            data={
                "job_description": "Python",
                "llm_explanations": "true",
            },
        )

    assert response.status_code == 200
    result = response.json()
    assert result["match_score"] == 100
    assert result["requirement_assessments"][0]["classification"] == "direct"
    assert result["llm_explanations"][0]["source"] == "gemini_selected_evidence"
    assert result["llm_explanations"][0]["evidence_quote"] == (
        "Developed a data preprocessing pipeline using Python."
    )
    assert "KEEP-PRIVATE" not in captured_prompt[0]
    assert provider_thread_ids[0] != route_thread_ids[0]


def test_api_invalid_gemini_quote_falls_back_without_changing_scores(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        "skills.llm_explanations.urlopen",
        lambda request, timeout: _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Python",
                }
            )
        ),
    )
    with TestClient(main.app) as client:
        response = client.post(
            "/analyze_match",
            files={
                "resume": (
                    "resume.txt",
                    b"Developed a data pipeline using Python.",
                    "text/plain",
                )
            },
            data={
                "job_description": "Python",
                "llm_explanations": "true",
            },
        )

    assert response.status_code == 200
    result = response.json()
    assert result["match_score"] == 100
    assert result["requirement_assessments"][0]["classification"] == "direct"
    assert result["llm_explanations"][0]["source"] == "deterministic"
    assert result["llm_explanations"][0]["evidence_quote"] is None


def test_api_payload_omissions_do_not_change_deterministic_assessments(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        llm_explanations,
        "MAX_EVIDENCE_SNIPPETS_PER_REQUEST",
        1,
    )
    monkeypatch.setattr(
        llm_explanations,
        "MAX_AGGREGATE_EVIDENCE_CHARS",
        1000,
    )
    captured_payloads = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        prompt = body["contents"][0]["parts"][0]["text"]
        captured_payloads.append(json.loads(prompt.splitlines()[-1]))
        return _FakeResponse(
            _provider_response(
                {
                    "skill_id": "python",
                    "evidence_ref": "python-0",
                    "quote": "Built a data pipeline using Python.",
                }
            )
        )

    monkeypatch.setattr("skills.llm_explanations.urlopen", fake_urlopen)
    resume = b"Built a data pipeline using Python. Tested the data pipeline using Python."
    with TestClient(main.app) as client:
        baseline = client.post(
            "/analyze_match",
            files={"resume": ("resume.txt", resume, "text/plain")},
            data={
                "job_description": "Python",
                "explainable_scoring": "true",
            },
        )
        with_gemini = client.post(
            "/analyze_match",
            files={"resume": ("resume.txt", resume, "text/plain")},
            data={
                "job_description": "Python",
                "llm_explanations": "true",
            },
        )

    assert baseline.status_code == with_gemini.status_code == 200
    baseline_result = baseline.json()
    result = with_gemini.json()
    assert result["match_score"] == baseline_result["match_score"]
    assert result["explainable_score"] == baseline_result["explainable_score"]
    assert result["requirement_assessments"] == baseline_result["requirement_assessments"]
    assert result["requirement_assessments"][0]["classification"] == "direct"
    assert result["llm_explanations"][0]["source"] == "deterministic"
    assert result["llm_explanations"][0]["evidence_quote"] is None
    expected_start = resume.decode("utf-8").rindex("Python")
    assert [
        item["evidence_id"] for item in captured_payloads[0]["evidence"]
    ] == [f"contextual:python:{expected_start}:{expected_start + len('Python')}"]
