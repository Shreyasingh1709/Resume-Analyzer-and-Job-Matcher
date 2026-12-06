# Resume Analyzer & Job Matcher

A full-stack resume analyzer with deterministic taxonomy-based skill extraction and contextual evidence matching. Optional Phase 4 semantic assessments and Phase 6 Gemini-assisted evidence explanations are available as explicit opt-ins; the default API score remains the deterministic Phase 1–3 score.

---

## Features
- Upload resumes and job descriptions (PDF or TXT)
- Extract key skills, programming languages, and technical terms
- Assess direct, approved related, weak, or missing evidence for job-description skills
- Compute a binary requirement-coverage score and suggest improvements
- Optionally assess semantic requirement-to-evidence matches using Sentence Transformers
- Optionally show per-requirement evidence, provenance, and an explainable coverage score
- Optionally use Gemini to select a verifiable evidence quote for a server-rendered explanation
- Interactive Streamlit frontend

---

## Project Structure

```
Resume Analyzer and Job Matcher/
|-- backend/
|   |-- main.py
|   |-- requirements.txt
|   |-- pytest.ini
|   |-- scripts/
|   |   `-- evaluate_semantic_matching.py
|   |-- skills/
|   |   |-- __init__.py
|   |   |-- contextual_matching.py
|   |   |-- explainable_scoring.py
|   |   |-- extract.py
|   |   |-- llm_explanations.py
|   |   |-- semantic_matching.py
|   |   `-- taxonomy.py
|   |-- tests/
|   |   |-- fixtures/
|   |   |   `-- semantic_evaluation.json
|   |   |-- test_contextual_matching.py
|   |   |-- test_explainable_scoring.py
|   |   |-- test_llm_explanations.py
|   |   |-- test_semantic_matching.py
|   |   `-- test_skill_extraction.py
|   `-- README.md
|-- frontend/
|   |-- app.py
|   `-- requirements.txt
`-- README.md
```
## Live Demo

[Open the app]([https://your-app-name.streamlit.app](https://shreyasingh1709-resume-analyzer-and-job-matc-frontendapp-hznf3o.streamlit.app/))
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
- **Optional Phase 4 semantic matching:** Sentence Transformers uses `sentence-transformers/all-MiniLM-L6-v2` on CPU. Semantic candidates must independently pass context, the calibrated cosine threshold (`0.5696798315329438`), and the practical-evidence gate. API semantic assessments are opt-in and limited to job-description sentences containing exactly one canonical skill. They do not alter the default response or score.
- **Optional Phase 5 explainable score:** Count each unique canonical job skill once if it has direct/approved-related support, or if semantic matching is explicitly enabled and it passes the same Phase 4 assessment policy. Weak and missing requirements count as unsupported. The returned explanation includes deterministic status, reason code, evidence source, and original offsets. The default `match_score` is unchanged.
- **Optional Phase 6 Gemini explanations:** Requires `GEMINI_API_KEY`; `GEMINI_MODEL` optionally overrides the default `gemini-4-hydrogen`. Enable only after user consent. The server deterministically selects evidence by practical-evidence strength, exact contextual skill relevance, requirement order, then evidence ID. A request sends at most 12 clause-level snippets, with each snippet capped at 240 characters and the sum of snippet-text characters capped at 1,800. This aggregate limit applies to snippet text, not the complete HTTP request body. Sent snippets include evidence IDs, sources, and truncation status; supported skill IDs/labels and deterministic classification/support/reason metadata are also sent. A contextual skill mention is included only within its bounded snippet, not duplicated in metadata. Gemini receives selected snippets rather than the resume as a separate document, but the selected snippets can contain all the text of a very short resume, including a one-clause resume. Other omitted evidence is not sent. Some qualifying evidence may be omitted at either cap; requirements without a transmitted snippet receive deterministic explanations without a Gemini quote. Gemini can quote only transmitted snippets; the server validates practical action-and-artifact evidence and does not let Gemini change classifications or scores. Invalid selections fall back to deterministic wording. Missing keys and provider failures are reported explicitly. The live provider path was not exercised because no API key is configured in this environment.
- **Score distinction:** `match_score` is the original contextual score and drives the suggestions. Optional `explainable_score` is unique canonical-requirement coverage and can include accepted semantic support only when semantic matching is enabled, so the two scores may differ.
- **Synthetic Phase 4 evaluation:** Reviewed synthetic data only; not a real-world benchmark. Calibration (6 requirements): precision 1.00, recall 1.00, F1 1.00. Held-out requirement metrics (6 requirements): precision 1.00, recall 0.50, F1 0.667, accuracy 0.667 (2 false negatives, 0 false positives). Held-out pair metrics (19 pairs): precision 1.00, recall 0.50, F1 0.667, accuracy 0.895. The selected threshold was calibrated without using held-out labels; held-out evidence-selection accuracy is not reported.
- **Input limitations:** PDF text is extracted with `pdfplumber`; TXT content is decoded as UTF-8. Scanned PDFs are not OCR-processed, and extraction is limited to the configured taxonomy and detection rules.
- **API request:** `POST /analyze_match` requires a `resume` file and accepts an optional `job_description_file` or `job_description` text. With optional fields omitted, the response keys remain `match_score` (integer), `extracted_skills` (string array), and `suggestions` (string array). Form fields `semantic_matching=true`, `explainable_scoring=true`, and `llm_explanations=true` opt into their additive outputs. Opt-in semantic, explainable, and Gemini responses may include evidence excerpts and original offsets from the resume submitted in that request; those excerpts are returned to that request's caller and are not persisted or shared between requests. The default response contains no evidence excerpts. If neither job-description field is provided, the endpoint returns HTTP 400. When both job-description fields are supplied, the file is used.
- **How to run:**
  1. `cd backend`
  2. `py -3.10 -m pip install -r requirements.txt`
  3. `py -3.10 -m uvicorn main:app --reload`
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
  - Optional explainable scoring and semantic evidence views
  - Explicit opt-in before selected evidence excerpts are sent to Gemini
  - Connects to backend at `http://localhost:8000/analyze_match`
- **How to run:**
  1. `cd frontend`
  2. `py -3.10 -m pip install -r requirements.txt`
  3. `py -3.10 -m streamlit run app.py`

Demo:
---

## Example Workflow
1. Start the backend server (see above)
2. Start the frontend Streamlit app (see above)
3. Open the Streamlit UI in your browser
4. Upload a resume and job description (PDF/TXT or paste text)
5. View extracted skills, match score, and suggestions for improvement
