import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base Directory
BASE_DIR = Path(__file__).parent

# Directories
RESUMES_DIR = BASE_DIR / "resumes"
REPORTS_DIR = BASE_DIR / "reports"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
JD_DIR = BASE_DIR / "job_descriptions"

# Ensure directories exist
for folder in [RESUMES_DIR, REPORTS_DIR, VECTOR_STORE_DIR, JD_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Model Configurations
LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash")
LLM_FALLBACK_MODELS = [
    model.strip()
    for model in os.getenv(
        "GEMINI_LLM_FALLBACK_MODELS",
        "gemini-2.0-flash,gemini-flash-latest,gemini-1.5-flash-latest,gemini-1.5-flash-002,gemini-1.5-flash-001",
    ).split(",")
    if model.strip()
]
EMBEDDING_MODEL = "models/gemini-embedding-2"
CHROMA_COLLECTION_NAME = "resumes_gemini"

# RAG Configurations
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_RESULTS = 10

# Scoring Weights
WEIGHTS = {
    "skill_match": 0.40,
    "experience": 0.30,
    "projects": 0.20,
    "education": 0.10
}
