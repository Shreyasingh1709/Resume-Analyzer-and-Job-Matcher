# Resume Analyzer & Job Matcher

A full-stack Phase 1 project that extracts catalogued skills from resumes and job descriptions, compares them with exact skill matching, and presents the results in a Streamlit UI. It does not use LLM-based understanding, semantic matching, embeddings, or contextual inference.

---

## Features
- Upload resumes and job descriptions (PDF or TXT)
- Extract key skills, programming languages, and technical terms
- Match resumes with job descriptions and compute a match score
- Suggest improvements for resumes based on missing skills
- Interactive Streamlit frontend

---

## Project Structure

```
Resume Analyzer and Job Matcher/
|-- backend/
|   |-- main.py
|   |-- requirements.txt
|   |-- pytest.ini
|   |-- skills/
|   |   |-- __init__.py
|   |   |-- extract.py
|   |   `-- taxonomy.py
|   |-- tests/
|   |   `-- test_skill_extraction.py
|   `-- README.md
|-- frontend/
|   |-- app.py
|   `-- requirements.txt
`-- README.md
```

---

## Backend
- **Framework:** FastAPI
- **Location:** `backend/`
- **Key file:** `main.py`
- **Endpoints:**
  - `POST /analyze_match` — Analyze and match resume with job description
  - `GET /` — Health check
- **Skills Extraction:**
  - `backend/skills/taxonomy.py` defines skills, canonical IDs, aliases, and related-skill relationships; `backend/skills/extract.py` extracts recognized skills and normalizes them to canonical IDs
  - Related skills are stored separately from aliases and do not affect matching
  - Matches by exact canonical-ID intersection, with score `int(len(matched) / max(len(job_skills), 1) * 100)`
  - Suggestions identify job-description skills missing from the resume
- **Input limitations:** PDF text is extracted with `pdfplumber`; TXT content is decoded as UTF-8. Scanned PDFs are not OCR-processed, and extraction is limited to the configured taxonomy and detection rules.
- **API request:** `POST /analyze_match` requires a `resume` file and accepts either an optional `job_description_file` or `job_description` text. PDF and TXT are supported; when both job-description fields are supplied, the file is used. The response includes `match_score`, `extracted_skills`, and `suggestions`.
- **How to run:**
  1. `cd backend`
  2. `pip install -r requirements.txt`
  3. `uvicorn main:app --reload`
  4. Visit [http://localhost:8000/docs](http://localhost:8000/docs) for API docs
- **Tests:** From `backend/`, run `python -m pytest -v`.

---

## Frontend
- **Framework:** Streamlit
- **Location:** `frontend/`
- **Key file:** `app.py`
- **Features:**
  - Upload resume and job description (file or text)
  - Displays extracted skills, match score, and suggestions
  - Connects to backend at `http://localhost:8000/analyze_match`
- **How to run:**
  1. `cd frontend`
  2. `pip install -r requirements.txt`
  3. `streamlit run app.py`

---

## Example Workflow
1. Start the backend server (see above)
2. Start the frontend Streamlit app (see above)
3. Open the Streamlit UI in your browser
4. Upload a resume and job description (PDF/TXT or paste text)
5. View extracted skills, match score, and suggestions for improvement
