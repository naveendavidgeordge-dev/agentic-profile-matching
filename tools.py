import json
from typing import List, Dict, Any
from langchain_core.output_parsers import PydanticOutputParser
from llm_utils import (
    CandidateComparison,
    InterviewQuestions,
    JobRequirements,
    build_llm,
    format_json_instructions,
    parse_pydantic_json,
)
from prompts import REQUIREMENTS_EXTRACTION_PROMPT, CANDIDATE_COMPARISON_PROMPT, INTERVIEW_QUESTION_PROMPT
from utils import logger

class AgentTools:
    """Tools available for the matching agent."""

    def __init__(self):
        self.llm = build_llm()
        self.requirements_parser = PydanticOutputParser(pydantic_object=JobRequirements)
        self.comparison_parser = PydanticOutputParser(pydantic_object=CandidateComparison)
        self.interview_parser = PydanticOutputParser(pydantic_object=InterviewQuestions)

    def extract_requirements(self, jd: str) -> Dict[str, Any]:
        """Extract structured requirements from JD."""
        prompt = REQUIREMENTS_EXTRACTION_PROMPT.format(
            jd=jd,
            format_instructions=format_json_instructions(self.requirements_parser)
        )
        response = self.llm.invoke(prompt)
        try:
            return parse_pydantic_json(response.content, self.requirements_parser)
        except Exception as e:
            logger.error(f"Failed to extract requirements: {str(e)}")
            return {}

    def compare_candidates(self, candidates: List[Dict], requirements: Dict) -> str:
        """Compare multiple candidates head-to-head."""
        candidates_data = json.dumps(candidates, indent=2)
        req_data = json.dumps(requirements, indent=2)
        prompt = CANDIDATE_COMPARISON_PROMPT.format(
            requirements=req_data,
            candidates_data=candidates_data,
            format_instructions=format_json_instructions(self.comparison_parser)
        )
        response = self.llm.invoke(prompt)
        try:
            comparison = parse_pydantic_json(response.content, self.comparison_parser)
            return json.dumps(comparison, indent=2)
        except Exception as e:
            logger.error(f"Failed to parse candidate comparison: {str(e)}")
            return response.content

    def generate_interview_questions(self, candidate: Dict, jd: str) -> Dict[str, Any]:
        """Generate personalized interview questions."""
        prompt = INTERVIEW_QUESTION_PROMPT.format(
            jd=jd,
            profile=json.dumps(candidate, indent=2),
            format_instructions=format_json_instructions(self.interview_parser)
        )
        response = self.llm.invoke(prompt)
        try:
            questions = parse_pydantic_json(response.content, self.interview_parser)
            return {"questions": json.dumps(questions, indent=2)}
        except Exception as e:
            logger.error(f"Failed to parse interview questions: {str(e)}")
            return {"questions": response.content}
