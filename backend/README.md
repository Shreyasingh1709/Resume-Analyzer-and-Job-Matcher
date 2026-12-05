# Resume Analyzer & Job Matcher Backend

The backend is a FastAPI service that extracts catalogued skills and occurrence-level resume evidence, then assesses job-description requirements with deterministic contextual rules. Opt-in Phase 4 semantic assessments and Phase 6 Gemini-assisted evidence explanations are additive; neither can replace the existing deterministic assessment.

## Setup

From this directory, install the dependencies and start the API:

```bash
py -3.10 -m pip install -r requirements.txt
py -3.10 -m uvicorn main:app --reload
```

The API is available at [http://localhost:8000](http://localhost:8000), with interactive documentation at [http://localhost:8000/docs](http://localhost:8000/docs).

Sentence Transformers runs on CPU and downloads `sentence-transformers/all-MiniLM-L6-v2` on first semantic use. No model is loaded for the default request.

Gemini explanations are optional. Set `GEMINI_API_KEY` in the backend process environment to enable them; optionally set `GEMINI_MODEL` (default: `gemini-4-hydrogen`). The API key is read from the environment and is never returned in API responses. The configured model must be available to the Google Gemini API account. See Google's [Gemini generateContent API documentation](https://ai.google.dev/gemini-api/docs/generate-content).

The Streamlit checkbox is an explicit Gemini opt-in. The server deterministically prioritizes snippets by practical-evidence strength, exact contextual skill relevance, requirement order, then evidence ID. A request sends at most 12 clause-level evidence snippets; each is limited to 240 characters and the sum of snippet-text characters is limited to 1,800. The aggregate limit counts snippet text, not the complete HTTP request body. Sent snippets include evidence IDs, sources, and truncation status. The request also includes supported skill IDs/labels and deterministic classification/support/reason metadata. A contextual skill mention is included only within its bounded snippet, not duplicated in metadata. Some qualifying evidence may be omitted when either cap is reached; omitted evidence is not sent. Gemini receives selected snippets rather than the resume as a separate document, but the selected snippets can contain all the text of a very short resume, including a one-clause resume. Do not enable it for resumes that should not be shared with Google.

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
| `semantic_matching` | Boolean | No | Opt into experimental semantic assessments; default `false`. |
| `explainable_scoring` | Boolean | No | Return the per-skill score breakdown; default `false`. |
| `llm_explanations` | Boolean | No | Opt into Gemini evidence selection and explanations; default `false`. |

Provide either `job_description_file` or `job_description`. If both are provided, the file is used. If neither is provided, the endpoint returns HTTP 400 with `{"error": "No job description provided."}`.

PDF extraction is selected using the uploaded MIME type `application/pdf` and performed with `pdfplumber`; all other uploads are decoded as UTF-8. Malformed PDFs and invalid UTF-8 text uploads return HTTP 400 with a generic client-safe message. The backend does not independently validate file extensions or file content. It does not perform OCR, so scanned or image-only PDFs may yield no text.

On success, the JSON response contains:

| Field | Type | Description |
| --- | --- | --- |
| `match_score` | Integer | Original contextual match percentage from 0 to 100; it drives the suggestions. |
| `extracted_skills` | String array | Canonical display names of skills found in the resume, including weak mentions. |
| `suggestions` | String array | Practical evidence to add for weak mentions, missing skills to add or highlight, and a general tailoring suggestion when the score is below 100. |

With all optional form fields omitted, the response remains exactly those three fields. Optional additions are:

| Field | Included when | Description |
| --- | --- | --- |
| `semantic_assessments` | `semantic_matching=true` | One result per single-canonical-skill requirement sentence, with similarity, reason code, and supporting evidence when available. It is advisory and does not change `match_score`. |
| `explainable_score` | `explainable_scoring=true` or `llm_explanations=true` | Integer percentage of unique canonical skill requirements supported by direct/approved-related evidence, or by an accepted semantic assessment when semantic matching is also enabled. It is separate from `match_score` and may differ. |
| `supported_requirements`, `total_requirements` | Same as `explainable_score` | Coverage numerator and denominator. Every canonical skill requirement is counted at most once. |
| `requirement_assessments` | Same as `explainable_score` | Per-skill classification, support source, reason code, semantic similarity when used, and evidence references with original offsets. |
| `llm_explanations` | `llm_explanations=true` | Server-rendered, evidence-grounded explanation text and the verified quote selected by Gemini. This does not change classifications or scores. |

The default response contains no resume evidence text. With `semantic_matching=true`, `semantic_assessments` may include evidence excerpts; with `explainable_scoring=true` or `llm_explanations=true`, `requirement_assessments` may include evidence text, context, and original offsets. These are returned to the caller of the request that submitted the resume for traceability; `llm_explanations` also returns a verified quote. The backend does not persist or share evidence between requests, and application code does not log resume evidence.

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

## Semantic matching and evaluation limits

`skills/semantic_matching.py` scores requirement/evidence sentence pairs with CPU cosine similarity from `sentence-transformers/all-MiniLM-L6-v2`. A positive semantic assessment requires all three independent gates: context eligibility, similarity at or above the unchanged calibrated threshold `0.5696798315329438`, and sufficient practical-evidence strength. Practical strength ranks eligible candidates but cannot bypass either other gate. The encoder is loaded lazily; model loading and inference failures are returned as HTTP 503 rather than silently falling back.

Only requirement sentences containing exactly one canonical skill are mapped to a skill ID for API-level semantic assessments. Multi-skill sentences are intentionally not assigned a semantic result because doing so could falsely attribute sentence-level evidence to each listed skill.

The reviewed evaluation fixture is synthetic and small, not a real-world performance benchmark. Its prior evaluation selected the threshold on calibration data only:

| Split / level | Count | Precision | Recall | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration requirements | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| Held-out requirements | 6 | 1.000 | 0.500 | 0.667 | 0.667 |
| Held-out candidate pairs | 19 | 1.000 | 0.500 | 0.667 | 0.895 |

The held-out set contained two false negatives and no false positives. Held-out evidence-selection accuracy is not reported by the evaluator. Do not tune the threshold against held-out labels or infer production performance from these results. Re-run the reviewed fixture from this directory with:

```bash
py -3.10 -m scripts.evaluate_semantic_matching tests\fixtures\semantic_evaluation.json
```

## Explainable scoring and Gemini

`skills/explainable_scoring.py` counts each unique skill requirement once. Direct or approved-related contextual support takes precedence; otherwise, an accepted Phase 4 semantic assessment can count when semantic matching is explicitly enabled. Weak and missing requirements count as unsupported. The score is `int(supported_requirements / total_requirements * 100)`, or zero when there are no requirements. This is additive; the existing `match_score` and default API response remain unchanged.

When opted in, `skills/llm_explanations.py` deterministically orders candidate evidence by existing practical-evidence strength, exact contextual skill relevance, requirement order, then evidence ID. The actual request includes no more than 12 evidence snippets and no more than 1,800 total snippet-text characters; each snippet is at most 240 characters. The aggregate counts the Python character length of each transmitted snippet, including truncation markers, but not JSON or metadata. Each transmitted snippet carries its evidence ID, source, reference, and truncation flag. The request also includes supported skill IDs/labels and deterministic classification/support/reason values; a contextual skill mention is not duplicated as separate metadata. Some qualifying evidence may be omitted because of either cap; omitted IDs and omission reasons are retained in internal selection metadata, are not sent to Gemini or returned by the API, and cannot be selected by the model. A supported requirement with no transmitted evidence receives a deterministic explanation without a Gemini quote. Gemini must return an exact quote from a transmitted snippet that contains practical action-and-technical-artifact evidence; contextual quotes must also retain the matched skill text from within the snippet. The server renders a fixed explanation template, so the model cannot write a new experience claim or change deterministic classifications or scores. Invalid model selections or malformed model responses fall back to deterministic wording without a Gemini quote; provider and rate-limit failures are surfaced as HTTP 502/429. Missing keys return HTTP 503. No API key is configured in the development environment, so live Gemini connectivity has not been verified.

Semantic evidence is assessed independently for each unique canonical requirement. A single original evidence span may support multiple distinct requirements when each pair independently passes the semantic gates; the output retains the original text offsets so repeated use is traceable. Duplicate assessments for the same canonical skill do not increase its requirement count.

This design deliberately avoids free-form generated claims to limit fabrication. The explanation is less conversational than unrestricted LLM prose, and the matching rules themselves remain conservative, taxonomy- and language-pattern-dependent.
