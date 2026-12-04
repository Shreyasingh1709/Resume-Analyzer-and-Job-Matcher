from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from typing import Optional
import pdfplumber

from skills.contextual_matching import EvidenceClassification, assess_requirements
from skills.extract import extract_skill_evidence, extract_skill_ids, names_for

app = FastAPI()

def extract_text_from_upload(file: UploadFile) -> str:
    if file.content_type == "application/pdf":
        file.file.seek(0)
        with pdfplumber.open(file.file) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        return text
    else:
        return file.file.read().decode("utf-8")

@app.post("/analyze_match")
async def analyze_match(
    resume: UploadFile = File(...),
    job_description_file: Optional[UploadFile] = File(None),
    job_description: Optional[str] = Form(None)
):
    resume_text = extract_text_from_upload(resume)
    if job_description_file:
        job_desc_text = extract_text_from_upload(job_description_file)
    elif job_description:
        job_desc_text = job_description
    else:
        return JSONResponse(status_code=400, content={"error": "No job description provided."})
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
    return {
        "match_score": match_score,
        "extracted_skills": names_for(resume_skills),
        "suggestions": suggestions,
    }

@app.get("/")
def root():
    return {"message": "Resume Analyzer & Job Matcher API"}
