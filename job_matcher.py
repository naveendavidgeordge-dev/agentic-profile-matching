from typing import List, Dict, Any
from langchain_core.output_parsers import PydanticOutputParser
from rag_engine import RAGEngine
from config import WEIGHTS
from llm_utils import CandidateScore, build_llm, format_json_instructions, parse_pydantic_json
from utils import logger

class JobMatcher:
    """Engine for ranking and matching candidates against job descriptions."""

    def __init__(self, rag_engine: RAGEngine):
        self.rag_engine = rag_engine
        self.llm = build_llm()
        self.score_parser = PydanticOutputParser(pydantic_object=CandidateScore)

    def match_candidates(self, jd_text: str, k: int = 10) -> Dict[str, Any]:
        """
        Main entry point for matching candidates to a JD.
        """
        # 1. Retrieve top K candidates using semantic search
        retrieved_docs = self.rag_engine.hybrid_search(jd_text, k=k)
        
        # 2. Score and Rank candidates
        ranked_candidates = []
        for doc in retrieved_docs:
            score_data = self._calculate_score(jd_text, doc.page_content, doc.metadata)
            
            ranked_candidates.append({
                "candidate_name": doc.metadata.get("candidate_name", "Unknown"),
                "resume_path": doc.metadata.get("source", "Unknown"),
                "match_score": score_data["total_score"],
                "matched_skills": score_data["matched_skills"],
                "relevant_excerpts": score_data["excerpts"],
                "reasoning": score_data["reasoning"],
                "metadata": doc.metadata
            })

        # Sort by match_score descending
        ranked_candidates.sort(key=lambda x: x["match_score"], reverse=True)

        return {
            "job_description": jd_text,
            "top_matches": ranked_candidates
        }

    def _calculate_score(self, jd: str, resume_content: str, metadata: Dict) -> Dict:
        """
        Calculate weighted score using LLM for precise alignment.
        """
        prompt = f"""
        Compare the Job Description (JD) with the Candidate's Resume.
        
        JD: {jd[:2000]}
        Resume: {resume_content[:3000]}
        
        Evaluate the candidate on the following criteria (0-100 for each):
        1. Skill Match (Weight: 40%)
        2. Experience Match (Weight: 30%)
        3. Projects Relevance (Weight: 20%)
        4. Education Alignment (Weight: 10%)

        {format_json_instructions(self.score_parser)}
        """
        try:
            response = self.llm.invoke(prompt)
            data = parse_pydantic_json(response.content, self.score_parser)
            
            # Calculate total weighted score
            total_score = (
                data["skill_score"] * WEIGHTS["skill_match"] +
                data["experience_score"] * WEIGHTS["experience"] +
                data["projects_score"] * WEIGHTS["projects"] +
                data["education_score"] * WEIGHTS["education"]
            )
            
            data["total_score"] = round(total_score, 2)
            return data
        except Exception as e:
            logger.error(f"Scoring failed for a candidate: {str(e)}")
            return {
                "total_score": 0,
                "matched_skills": [],
                "excerpts": [],
                "reasoning": f"Error during scoring: {str(e)}"
            }
