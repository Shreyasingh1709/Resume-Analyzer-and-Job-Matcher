import streamlit as st
import requests
import io

st.set_page_config(page_title="Resume Analyzer & Job Matcher", layout="centered")
st.title("Resume Analyzer & Job Matcher")

st.markdown("""
Upload your resume (PDF/TXT) and job description (PDF/TXT).\
Get a match score, extracted skills, and suggestions to improve your resume!
""")



# Resume upload
resume_file = st.file_uploader("Upload Resume (PDF or TXT)", type=["pdf", "txt"], key="resume")

# Job description upload or paste
st.markdown("**Job Description** (upload a file or paste below)")
job_file = st.file_uploader("Upload Job Description (PDF or TXT)", type=["pdf", "txt"], key="jobdesc")
job_description = st.text_area("Or paste Job Description", height=200)
include_explainable = st.checkbox(
    "Show explainable per-skill scoring",
    value=False,
)
include_semantic = st.checkbox(
    "Include experimental semantic evidence assessment",
    value=False,
)
include_gemini = st.checkbox(
    "Send bounded resume evidence excerpts to Google Gemini for quote selection",
    value=False,
)
st.caption(
    "If enabled, the server sends at most 12 clause-level evidence snippets: no more "
    "than 240 characters each and 1,800 snippet-text characters total. It prioritizes "
    "stronger practical evidence, then exact contextual skill relevance, requirement "
    "order, and evidence ID; some qualifying evidence may be omitted. Sent snippets "
    "include evidence IDs, source, and truncation status. The request also includes "
    "supported skill IDs/labels and deterministic classification, support-source, and "
    "reason-code metadata. A contextual skill mention is present only as part of its "
    "bounded snippet, not sent separately. Gemini receives selected snippets rather "
    "than a separate resume document, but they can contain all the text of a very short "
    "resume, including a one-clause resume. The 1,800-character limit applies to "
    "snippet text, not the complete HTTP request body."
)
st.caption(
    "When semantic matching, explainable scoring, or Gemini explanations are enabled, "
    "the API response may include evidence excerpts and offsets from this submitted "
    "resume. They are returned to this request's caller and are not persisted or "
    "shared between requests."
)

analyze = st.button("Analyze & Match")

if analyze:
    if not resume_file or (not job_file and not job_description.strip()):
        st.warning("Please upload a resume and provide a job description (upload or paste).")
    else:
        files = {"resume": (resume_file.name, resume_file, resume_file.type)}
        data = {}
        if job_file:
            files["job_description_file"] = (job_file.name, job_file, job_file.type)
        elif job_description.strip():
            data["job_description"] = job_description
        if include_explainable:
            data["explainable_scoring"] = "true"
        if include_semantic:
            data["semantic_matching"] = "true"
        if include_gemini:
            data["llm_explanations"] = "true"
        try:
            response = requests.post(
                "http://localhost:8000/analyze_match", files=files, data=data if data else None, timeout=60
            )
            if response.status_code == 200:
                result = response.json()
                st.subheader("Match Score")
                st.metric("Score", f"{result.get('match_score', 0)}%")
                st.caption(
                    "This score uses direct and approved-related contextual support "
                    "and drives the suggestions below. Explainable requirement "
                    "coverage is a separate score and may also count accepted "
                    "semantic evidence when enabled."
                )
                st.subheader("Extracted Skills & Experience")
                st.write(result.get("extracted_skills", "-"))
                st.subheader("Suggestions for Improvement")
                st.write(result.get("suggestions", "-"))
                if "explainable_score" in result:
                    st.subheader("Explainable Requirement Score")
                    st.metric(
                        "Supported requirement coverage",
                        f"{result['explainable_score']}%",
                    )
                    st.caption(
                        f"{result['supported_requirements']} of "
                        f"{result['total_requirements']} unique skill requirements "
                        "are supported. Contextual support is preferred; semantic "
                        "support is counted only when explicitly enabled."
                    )
                    for requirement in result["requirement_assessments"]:
                        with st.expander(
                            f"{requirement['skill']}: "
                            f"{requirement['classification']}"
                        ):
                            st.write(f"Reason: {requirement['reason_code']}")
                            if requirement["support_source"] is not None:
                                st.write(
                                    f"Support source: {requirement['support_source']}"
                                )
                            if requirement["semantic_similarity"] is not None:
                                st.caption(
                                    "Cosine similarity: "
                                    f"{requirement['semantic_similarity']:.3f}"
                                )
                            for evidence in requirement["evidence"]:
                                st.write(f"Evidence: {evidence['text']}")
                                st.caption(
                                    f"Resume offsets: {evidence['start']}-"
                                    f"{evidence['end']}"
                                )
                if "semantic_assessments" in result:
                    st.subheader("Experimental Semantic Evidence")
                    st.caption(
                        "Advisory only. These assessments do not affect the match score."
                    )
                    assessments = result["semantic_assessments"]
                    if not assessments:
                        st.info(
                            "No single-skill requirement sentences were available for "
                            "semantic assessment."
                        )
                    for assessment in assessments:
                        with st.expander(assessment["requirement"]):
                            if assessment["classification"] == "semantic":
                                st.success("Practical semantic match")
                            else:
                                st.info(
                                    "No semantic match: "
                                    f"{assessment['reason_code'] or 'not assessed'}"
                                )
                            if assessment["similarity"] is not None:
                                st.caption(
                                    f"Cosine similarity: {assessment['similarity']:.3f}"
                                )
                            evidence = assessment["evidence"]
                            if evidence is not None:
                                st.write(f"Evidence: {evidence['text']}")
                if "llm_explanations" in result:
                    st.subheader("Evidence-grounded Explanations")
                    st.caption(
                        "Gemini only selects a verifiable evidence excerpt; the "
                        "server renders the explanation and keeps all classifications "
                        "and scores deterministic."
                    )
                    for explanation in result["llm_explanations"]:
                        st.write(explanation["explanation"])
            else:
                st.error(f"Error: {response.text}")
        except Exception as e:
            st.error(f"Failed to connect to backend: {e}")
