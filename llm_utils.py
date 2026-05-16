import json
import re
from typing import Any, Dict, List

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from pydantic import BaseModel, Field

from config import GOOGLE_API_KEY, LLM_FALLBACK_MODELS, LLM_MODEL
from utils import logger


class GeminiChatModel:
    """Small compatibility wrapper that retries known Gemini 1.5 Flash aliases."""

    def __init__(self, model: str, fallback_models: List[str]):
        self.models = [model, *[m for m in fallback_models if m != model]]
        self._clients = {
            model_name: ChatGoogleGenerativeAI(
                model=model_name,
                temperature=0,
                google_api_key=GOOGLE_API_KEY,
            )
            for model_name in self.models
        }

    def invoke(self, prompt: str):
        last_error = None
        for model_name in self.models:
            try:
                return self._clients[model_name].invoke(prompt)
            except ChatGoogleGenerativeAIError as exc:
                last_error = exc
                if "NOT_FOUND" not in str(exc) and "404" not in str(exc):
                    raise
                logger.warning(
                    "Gemini model '%s' was unavailable; trying the next configured model.",
                    model_name,
                )
        raise last_error


def build_llm() -> GeminiChatModel:
    """Create the shared Gemini chat model used by all agent components."""
    return GeminiChatModel(LLM_MODEL, LLM_FALLBACK_MODELS)


class ResumeMetadata(BaseModel):
    candidate_name: str = "Unknown"
    skills: List[str] = Field(default_factory=list)
    experience_years: int = 0
    education: str = "Unknown"
    projects: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)


class JobRequirements(BaseModel):
    must_have_skills: List[str] = Field(default_factory=list)
    nice_to_have_skills: List[str] = Field(default_factory=list)
    min_years_experience: int = 0
    education_requirements: str = ""
    certifications: List[str] = Field(default_factory=list)
    key_responsibilities: List[str] = Field(default_factory=list)


class CandidateScore(BaseModel):
    skill_score: int = 0
    experience_score: int = 0
    projects_score: int = 0
    education_score: int = 0
    matched_skills: List[str] = Field(default_factory=list)
    excerpts: List[str] = Field(default_factory=list)
    reasoning: str = ""


class CandidateComparison(BaseModel):
    summary: str = ""
    candidate_assessments: List[Dict[str, Any]] = Field(default_factory=list)
    final_recommendation: str = ""


class InterviewQuestions(BaseModel):
    technical_questions: List[str] = Field(default_factory=list)
    behavioral_questions: List[str] = Field(default_factory=list)
    project_specific_questions: List[str] = Field(default_factory=list)


def format_json_instructions(parser: PydanticOutputParser) -> str:
    return (
        "Return only valid JSON. Do not include markdown fences, prose, comments, "
        "or trailing commas.\n"
        f"{parser.get_format_instructions()}"
    )


def parse_pydantic_json(response_text: str, parser: PydanticOutputParser) -> Dict[str, Any]:
    """Parse Gemini output with Pydantic first, then a conservative JSON fallback."""
    try:
        return parser.parse(response_text).model_dump()
    except OutputParserException:
        match = re.search(r"\{.*\}", response_text, flags=re.DOTALL)
        if not match:
            raise
        return parser.parse(json.dumps(json.loads(match.group(0)))).model_dump()
