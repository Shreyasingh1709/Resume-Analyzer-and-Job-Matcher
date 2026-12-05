from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from typing import Optional
import pdfplumber
from pdfplumber.utils.exceptions import PdfminerException
from starlette.concurrency import run_in_threadpool

from skills.contextual_matching import EvidenceClassification, assess_requirements
from skills.explainable_scoring import (
    RequirementScore,
    calculate_explainable_score,
)
from skills.extract import extract_skill_evidence, extract_skill_ids, names_for
from skills.llm_explanations import ExplanationError, explain_requirements
from skills.semantic_matching import (
    SemanticAssessment,
    SemanticClassification,
    score_candidates,
    select_semantic_assessments,
)
from skills.text_segments import (
    TextSpan,
    extract_evidence_clauses,
    extract_requirement_sentences,
)

app = FastAPI()

SEMANTIC_MATCH_THRESHOLD = 0.5696798315329438


class InvalidDocumentError(ValueError):
    pass


def extract_text_from_upload(file: UploadFile) -> str:
    if file.content_type == "application/pdf":
        try:
            file.file.seek(0)
            with pdfplumber.open(file.file) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        except (PdfminerException, ValueError) as error:
            raise InvalidDocumentError from error
    try:
        return file.file.read().decode("utf-8")
    except UnicodeDecodeError as error:
        raise InvalidDocumentError from error

@app.post("/analyze_match")
async def analyze_match(
    resume: UploadFile = File(...),
    job_description_file: Optional[UploadFile] = File(None),
    job_description: Optional[str] = Form(None),
    semantic_matching: bool = Form(False),
    explainable_scoring: bool = Form(False),
    llm_explanations: bool = Form(False),
):
    try:
        resume_text = await run_in_threadpool(extract_text_from_upload, resume)
        if job_description_file:
            job_desc_text = await run_in_threadpool(
                extract_text_from_upload, job_description_file
            )
        elif job_description:
            job_desc_text = job_description
        else:
            return JSONResponse(
                status_code=400,
                content={"error": "No job description provided."},
            )
    except InvalidDocumentError:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Uploaded document must be a valid PDF or UTF-8 text file."
            },
        )
    resume_skills = extract_skill_ids(resume_text)
    job_skills = extract_skill_ids(job_desc_text)
    assessments = assess_requirements(
        job_skills,
        extract_skill_evidence(resume_text),
        resume_text,
    )
    supported = {
        assessment.required_skill_id
        for assessment in assessments
        if assessment.classification
        in {EvidenceClassification.DIRECT, EvidenceClassification.RELATED}
    }
    weak = {
        assessment.required_skill_id
        for assessment in assessments
        if assessment.classification is EvidenceClassification.WEAK
    }
    missing = {
        assessment.required_skill_id
        for assessment in assessments
        if assessment.classification is EvidenceClassification.MISSING
    }
    match_score = int(len(supported) / max(len(job_skills), 1) * 100)
    suggestions = [
        f"Add practical evidence for skill: {name}"
        for name in names_for(weak)
    ]
    suggestions.extend(
        f"Add or highlight skill: {name}"
        for name in names_for(missing)
    )
    if match_score < 100:
        suggestions.append("Tailor your resume to better match the job description.")
    result = {
        "match_score": match_score,
        "extracted_skills": names_for(resume_skills),
        "suggestions": suggestions,
    }
    semantic_assessments: list[tuple[str, SemanticAssessment]] = []
    if semantic_matching:
        try:
            semantic_assessments = await run_in_threadpool(
                _semantic_assessments,
                job_desc_text,
                resume_text,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            return JSONResponse(
                status_code=503,
                content={"error": f"Semantic matching unavailable: {error}"},
            )
        result["semantic_assessments"] = [
            _semantic_assessment_payload(skill_id, assessment)
            for skill_id, assessment in semantic_assessments
        ]
    if explainable_scoring or llm_explanations:
        semantic_assessments_by_skill: dict[str, list[SemanticAssessment]] = {}
        for skill_id, assessment in semantic_assessments:
            semantic_assessments_by_skill.setdefault(skill_id, []).append(assessment)
        score_details = calculate_explainable_score(
            assessments,
            semantic_assessments_by_skill,
        )
        if explainable_scoring or llm_explanations:
            result["explainable_score"] = score_details.score
            result["supported_requirements"] = score_details.supported_requirements
            result["total_requirements"] = score_details.total_requirements
            result["requirement_assessments"] = [
                _requirement_score_payload(item)
                for item in score_details.requirements
            ]
        if llm_explanations:
            try:
                generated_explanations = await run_in_threadpool(
                    explain_requirements,
                    score_details.requirements,
                )
            except ExplanationError as error:
                return JSONResponse(
                    status_code=error.status_code,
                    content={"error": str(error)},
                )
            result["llm_explanations"] = [
                {
                    "skill_id": item.skill_id,
                    "explanation": item.explanation,
                    "source": item.source,
                    "evidence_ref": item.evidence_ref,
                    "evidence_quote": item.evidence_quote,
                }
                for item in generated_explanations
            ]
    return result


def _semantic_assessments(
    job_description: str,
    resume_text: str,
) -> list[tuple[str, SemanticAssessment]]:
    requirements_with_skills = []
    for sentence in extract_requirement_sentences(job_description):
        skill_ids = extract_skill_ids(sentence.text)
        if len(skill_ids) != 1:
            continue
        skill_id = next(iter(skill_ids))
        requirements_with_skills.append(
            (
                TextSpan(
                    id=f"{skill_id}:{sentence.start}",
                    text=sentence.text,
                    start=sentence.start,
                    end=sentence.end,
                ),
                skill_id,
            )
        )
    if not requirements_with_skills:
        return []

    requirements = [item[0] for item in requirements_with_skills]
    evidence = extract_evidence_clauses(resume_text)
    candidates = score_candidates(requirements, evidence)
    assessments = select_semantic_assessments(
        requirements,
        candidates,
        threshold=SEMANTIC_MATCH_THRESHOLD,
    )
    skill_id_by_requirement = {
        requirement.id: skill_id
        for requirement, skill_id in requirements_with_skills
    }
    return [
        (skill_id_by_requirement[assessment.requirement.id], assessment)
        for assessment in assessments
    ]


def _semantic_assessment_payload(
    skill_id: str,
    assessment: SemanticAssessment,
) -> dict:
    return {
        "requirement_id": assessment.requirement.id,
        "skill_id": skill_id,
        "requirement": assessment.requirement.text,
        "classification": (
            assessment.classification.value
            if assessment.classification is SemanticClassification.SEMANTIC
            else None
        ),
        "similarity": assessment.similarity,
        "reason_code": assessment.reason_code,
        "evidence": (
            {
                "text": assessment.evidence.text,
                "start": assessment.evidence.start,
                "end": assessment.evidence.end,
            }
            if assessment.evidence is not None
            else None
        ),
    }


def _requirement_score_payload(requirement: RequirementScore) -> dict:
    return {
        "skill_id": requirement.skill_id,
        "skill": names_for({requirement.skill_id})[0],
        "classification": requirement.classification,
        "support_source": requirement.support_source,
        "reason_code": requirement.reason_code,
        "semantic_similarity": requirement.semantic_similarity,
        "evidence": [
            {
                "text": item.text,
                "start": item.start,
                "end": item.end,
                "context": item.context,
                "source": item.source,
                "skill_id": item.skill_id,
                "section": item.section,
            }
            for item in requirement.evidence
        ],
    }


@app.get("/")
def root():
    return {"message": "Resume Analyzer & Job Matcher API"}
