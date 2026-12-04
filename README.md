# Resume Analyzer & Job Matcher

A full-stack project that extracts catalogued skills and their resume evidence, then performs deterministic contextual matching against job-description requirements. Results are presented in a Streamlit UI. The backend does not use LLMs, embeddings, semantic similarity, or external AI APIs.

---

## Features
- Upload resumes and job descriptions (PDF or TXT)
- Extract key skills, programming languages, and technical terms
- Assess direct, approved related, weak, or missing evidence for job-description skills
- Compute a binary requirement-coverage score and suggest improvements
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
|   |   |-- contextual_matching.py
|   |   |-- extract.py
|   |   `-- taxonomy.py
|   |-- tests/
|   |   |-- test_contextual_matching.py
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
  - `backend/skills/taxonomy.py` defines skills, canonical IDs, aliases, and directed relationships; `backend/skills/extract.py` extracts canonical skill IDs and occurrence-level evidence.
  - `backend/skills/contextual_matching.py` classifies each requirement as direct, related, weak, or missing using deterministic action-and-context rules.
  - Direct evidence requires an action-skill relationship in the same clause. A mention alone is weak, not demonstrated experience.
  - Related evidence requires both an exact directed taxonomy relationship and explicit allowlist approval. The production allowlist is empty; taxonomy relationships do not support requirements by default. No reverse or transitive support is inferred.
  - Only direct and approved related requirements count toward the score: `int((supported_requirements / max(total_requirements, 1)) * 100)`.
  - Suggestions distinguish skills that are mentioned without practical evidence from skills with no supporting evidence.
- **Input limitations:** PDF text is extracted with `pdfplumber`; TXT content is decoded as UTF-8. Scanned PDFs are not OCR-processed, and extraction is limited to the configured taxonomy and detection rules.
- **API request:** `POST /analyze_match` requires a `resume` file and accepts an optional `job_description_file` or `job_description` text. The response keys remain `match_score` (integer), `extracted_skills` (string array), and `suggestions` (string array); if neither job-description field is provided, the endpoint returns HTTP 400. When both job-description fields are supplied, the file is used.
- **How to run:**
  1. `cd backend`
  2. `pip install -r requirements.txt`
  3. `uvicorn main:app --reload`
  4. Visit [http://localhost:8000/docs](http://localhost:8000/docs) for API docs
- **Tests:** From `backend/`, run `py -3.10 -m pytest -v`.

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
