import streamlit as st
import pandas as pd
import json
from matching_agent import MatchingAgent
from rag_engine import RAGEngine
from fs_tools import FileSystemTools
from config import RESUMES_DIR
import os

# Page Config
st.set_page_config(page_title="Agentic Profile Matcher", layout="wide")

# Initialize Session State
if "agent" not in st.session_state:
    st.session_state.agent = MatchingAgent()
if "rag" not in st.session_state:
    st.session_state.rag = RAGEngine()
if "results" not in st.session_state:
    st.session_state.results = None

st.title("🚀 Agentic Profile Matching System")
st.markdown("---")

# Sidebar - Configuration and Ingestion
with st.sidebar:
    st.header("Settings")
    if st.button("Ingest Resumes from Folder"):
        with st.spinner("Ingesting resumes..."):
            st.session_state.rag.ingest_resumes(str(RESUMES_DIR))
            st.success("Resumes ingested successfully!")
    
    st.markdown("---")
    st.info("Upload new resumes to the `resumes/` folder before ingesting.")

# Main Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Job Description")
    jd_input = st.text_area("Paste the Job Description here:", height=300)
    
    if st.button("Find Best Matches"):
        if jd_input:
            with st.spinner("Agent is analyzing and matching..."):
                result = st.session_state.agent.run(jd_input)
                st.session_state.results = result
                st.success("Analysis Complete!")
        else:
            st.error("Please provide a Job Description.")

with col2:
    st.subheader("Extracted Requirements")
    if st.session_state.results:
        reqs = st.session_state.results.get("requirements", {})
        st.json(reqs)
    else:
        st.write("Results will appear here.")

# Results Table
if st.session_state.results:
    st.markdown("---")
    st.subheader("Ranked Candidates")
    
    candidates = st.session_state.results.get("ranked_candidates", [])
    if candidates:
        df = pd.DataFrame(candidates)
        # Select and reorder columns for display
        display_df = df[["candidate_name", "match_score", "reasoning", "resume_path"]]
        st.dataframe(display_df, use_container_width=True)
        
        # Details View
        selected_candidate = st.selectbox("Select a candidate for deep dive:", [c["candidate_name"] for c in candidates])
        
        if selected_candidate:
            c_data = next(c for c in candidates if c["candidate_name"] == selected_candidate)
            
            c1, c2 = st.columns(2)
            with c1:
                st.write(f"**Score:** {c_data['match_score']}/100")
                st.write(f"**Skills:** {', '.join(c_data['matched_skills'])}")
            
            with c2:
                if st.button(f"Generate Interview Questions for {selected_candidate}"):
                    questions = st.session_state.agent.tools.generate_interview_questions(c_data, jd_input)
                    st.info(questions["questions"])

# Refinement Section
if st.session_state.results:
    st.markdown("---")
    st.subheader("Iterative Refinement")
    feedback = st.text_input("Add feedback to refine search (e.g., 'Prioritize AWS experience'):")
    if st.button("Refine Search"):
        with st.spinner("Re-ranking candidates..."):
            # Update state with feedback and run again
            st.session_state.results["human_feedback"] = feedback
            updated_results = st.session_state.agent.workflow.invoke(st.session_state.results)
            st.session_state.results = updated_results
            st.rerun()
