# Agentic Profile Matching System

A production-grade AI recruiter copilot built with **LangGraph**, **LangChain**, and **RAG** architecture. This system enables recruiters to perform semantic resume retrieval, intelligent candidate ranking, and iterative refinement through a conversational interface.

## Architecture

The system follows a modular agentic design:

1. **File System Tools (`fs_tools.py`)**: Robust handlers for PDF, DOCX, and TXT extraction.
2. **RAG Engine (`rag_engine.py`)**: Persistent **ChromaDB** vector store using **Google Gemini embeddings** with hybrid search (semantic + metadata filtering).
3. **Job Matching Engine (`job_matcher.py`)**: Weighted scoring system (Skill: 40%, Exp: 30%, Projects: 20%, Edu: 10%) with Gemini-powered reasoning.
4. **Agent Orchestration (`matching_agent.py`)**: Stateful workflow managed by **LangGraph**, supporting human-in-the-loop feedback.
5. **Recruiter UI (`app.py`)**: Professional **Streamlit** dashboard for seamless interaction.

### LangGraph Workflow

- **START** -> Parse JD & Extract Requirements
- -> Semantic Search & Metadata Filtering
- -> Deep Scoring & Ranking
- -> Report Generation
- -> **Human Feedback Loop** (Recruiter refines criteria)
- -> Re-rank & Update -> **END**

## Setup Instructions

1. **Clone the Repository**:
    ```bash
    git clone <repo-url>
    cd agentic-profile-matching
    ```

2. **Create a Virtual Environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3. **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4. **Configure Environment**:
    Create a `.env` file based on `.env.example`:
    ```env
    GOOGLE_API_KEY=your_google_api_key_here
    ```

5. **Prepare Data**:
    Place candidate resumes (PDF/DOCX) in the `resumes/` directory.

6. **Run the Application**:
    ```bash
    streamlit run app.py
    ```

## Usage Examples

### Sample Recruiter Queries

- "Find candidates with 5+ years of experience in React and Node.js."
- "Prioritize candidates who have worked on AWS cloud migration projects."
- "Re-rank results and focus more on candidates with a Master's degree."

### Hybrid Search Explanation

The system uses a two-stage retrieval process:

1. **Semantic Search**: Finds candidates with conceptually similar experience using vector embeddings.
2. **Keyword/Metadata Filtering**: Enforces "must-have" skills and experience thresholds extracted from the JD.

## Gemini Migration Notes

- Chat completions use `ChatGoogleGenerativeAI` with a Flash Gemini model.
- The default chat model is `gemini-2.5-flash` because this API project does not expose Gemini 1.5 Flash for `generateContent`. If your Google API project exposes Gemini 1.5 Flash, set `GEMINI_LLM_MODEL=gemini-1.5-flash-latest` in `.env`.
- Embeddings use `GoogleGenerativeAIEmbeddings` with `models/embedding-001`.
- The required environment variable is `GOOGLE_API_KEY`; OpenAI environment variables are no longer used.
- The Chroma collection is `resumes_gemini` because Gemini embeddings have a different vector dimension than prior OpenAI embeddings. Re-run resume ingestion after setting `GOOGLE_API_KEY` to populate the Gemini-backed collection.
- Structured JSON responses are parsed with `PydanticOutputParser` to handle Gemini formatting variations reliably.

## Performance & Explainability

- **Explainability**: Every candidate score includes a detailed "Reasoning" field explaining why they were ranked at that position.
- **Metrics**: The system logs retrieval and ranking latency to ensure production-level responsiveness.

## Future Improvements

- Multi-language resume support.
- Integration with external ATS APIs.
- Automated email outreach for top-ranked candidates.
- Advanced bias-detection in ranking logic.

---

Built for Modern Recruiters.
