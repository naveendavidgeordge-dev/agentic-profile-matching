from typing import List, Dict, Any, TypedDict, Annotated
import operator

class AgentState(TypedDict):
    """The state of the matching agent workflow."""
    job_description: str
    conversation_history: Annotated[List[Dict[str, str]], operator.add]
    requirements: Dict[str, Any]
    retrieved_candidates: List[Dict[str, Any]]
    ranked_candidates: List[Dict[str, Any]]
    comparison_results: str
    interview_questions: Dict[str, Any]
    human_feedback: str
    final_report: Dict[str, Any]
    next_step: str  # Control flow
