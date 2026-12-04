# Resume Analyzer & Job Matcher Backend

The backend is a FastAPI service that extracts catalogued skills and occurrence-level resume evidence, then deterministically assesses evidence for job-description requirements. It does not use LLMs, embeddings, semantic similarity, external AI APIs, or transformer-based NER.

## Setup

From this directory, install the dependencies and start the API:

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

The API is available at [http://localhost:8000](http://localhost:8000), with interactive documentation at [http://localhost:8000/docs](http://localhost:8000/docs).

Run the backend tests from this directory with Python 3.10:

```bash
py -3.10 -m pytest -v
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
| `extracted_skills` | String array | Canonical display names of skills found in the resume, including weak mentions. |
| `suggestions` | String array | Practical evidence to add for weak mentions, missing skills to add or highlight, and a general tailoring suggestion when the score is below 100. |

## Skill extraction and contextual matching

`skills/taxonomy.py` defines skills, canonical IDs, aliases, and directed relationships. `skills/extract.py` normalizes recognized aliases to canonical IDs and can capture every occurrence as `SkillEvidence`, including its matched alias, original-text offsets, sentence, and detected section. Extraction is limited to the configured taxonomy and detection rules; it does not infer unlisted skills or synonyms.

`skills/contextual_matching.py` assesses each canonical job requirement as `direct`, `related`, `weak`, or `missing`:

```text
direct: the exact skill has practical action-and-skill evidence in the same clause
related: an explicitly allowlisted directed taxonomy relationship has qualifying practical evidence
weak: the exact skill is mentioned, but practical use is not established
missing: neither direct nor eligible related evidence is present
```

The related-support allowlist is empty by default. A taxonomy relationship alone does not establish support; reverse and transitive relationships are not inferred. Action cues are conservative deterministic rules, not a language model. Projects and Experience labels can corroborate an evidence record, but a section heading or skill mention alone never demonstrates practical use.

The score counts only direct and explicitly approved related requirements:

```text
int((supported_requirements / max(total_requirements, 1)) * 100)
```

Weak and missing requirements do not count as supported. Suggestions distinguish a weak mention from a skill with no supporting evidence. The API response schema and endpoint behavior remain unchanged.

The [Streamlit frontend](../frontend/) sends requests to this API.
