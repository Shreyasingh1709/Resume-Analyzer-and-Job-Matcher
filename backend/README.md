# Resume Analyzer & Job Matcher Backend

The backend is a FastAPI service for extracting catalogued skills from resumes and job descriptions, then comparing them using the Phase 1 matching algorithm. It does not use an LLM, embeddings, semantic matching, contextual inference, or transformer-based NER.

## Setup

From this directory, install the dependencies and start the API:

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

The API is available at [http://localhost:8000](http://localhost:8000), with interactive documentation at [http://localhost:8000/docs](http://localhost:8000/docs).

Run the backend tests from this directory with:

```bash
python -m pytest -v
```

## Endpoints

### `GET /`

Returns an API status message.

### `POST /analyze_match`

Accepts `multipart/form-data`:

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `resume` | File | Yes | Resume file in PDF or UTF-8 TXT format. |
| `job_description_file` | File | No | Job description in PDF or UTF-8 TXT format. |
| `job_description` | Text | No | Pasted job description. |

Provide either `job_description_file` or `job_description`. If both are provided, the file is used. If neither is provided, the endpoint returns HTTP 400 with `{"error": "No job description provided."}`.

PDF extraction is selected using the uploaded MIME type `application/pdf` and performed with `pdfplumber`; all other uploads are decoded as UTF-8. The backend does not independently validate file extensions or file content. It does not perform OCR, so scanned or image-only PDFs may yield no text.

On success, the JSON response contains:

| Field | Type | Description |
| --- | --- | --- |
| `match_score` | Integer | Match percentage from 0 to 100. |
| `extracted_skills` | String array | Canonical display names of skills found in the resume. |
| `suggestions` | String array | Missing job skills to add or highlight, plus a general tailoring suggestion when the score is below 100. |

## Phase 1 extraction and matching

`skills/taxonomy.py` defines skills, canonical IDs, aliases, and related-skill relationships. `skills/extract.py` finds recognized aliases in the input and normalizes them to canonical skill IDs. Related skills are stored separately from aliases; they do not make a match and do not affect scoring.

Matching uses exact intersection of the resume and job-description canonical skill IDs. The score is:

```text
int(len(matched) / max(len(job_skills), 1) * 100)
```

Suggestions identify job-description skills that are absent from the resume. Extraction is limited to the configured taxonomy and detection rules; it does not infer skills from context or understand unlisted synonyms.

The [Streamlit frontend](../frontend/) sends requests to this API.
