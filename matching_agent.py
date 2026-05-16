from typing import Dict, Any
from langgraph.graph import StateGraph, END, START
from state import AgentState
from tools import AgentTools
from job_matcher import JobMatcher
from rag_engine import RAGEngine
from utils import logger

class MatchingAgent:
    """LangGraph-based agent orchestration for candidate matching."""

    def __init__(self):
        self.rag_engine = RAGEngine()
        self.matcher = JobMatcher(self.rag_engine)
        self.tools = AgentTools()
        self.workflow = self._build_workflow()

    def _build_workflow(self):
        """Build the LangGraph state machine."""
        builder = StateGraph(AgentState)

        # Define Nodes
        builder.add_node("extract_requirements", self.node_extract_requirements)
        builder.add_node("search_and_rank", self.node_search_and_rank)
        builder.add_node("generate_report", self.node_generate_report)
        builder.add_node("handle_feedback", self.node_handle_feedback)

        # Define Edges
        builder.add_edge(START, "extract_requirements")
        builder.add_edge("extract_requirements", "search_and_rank")
        builder.add_edge("search_and_rank", "generate_report")
        
        # Human Feedback Loop
        builder.add_conditional_edges(
            "generate_report",
            self.should_continue,
            {
                "continue": "handle_feedback",
                "end": END
            }
        )
        builder.add_edge("handle_feedback", "search_and_rank")

        return builder.compile()

    # --- Nodes ---

    def node_extract_requirements(self, state: AgentState):
        logger.info("Node: Extracting requirements")
        jd = state["job_description"]
        requirements = self.tools.extract_requirements(jd)
        return {"requirements": requirements}

    def node_search_and_rank(self, state: AgentState):
        logger.info("Node: Searching and ranking candidates")
        jd = state["job_description"]
        # In a real scenario, we might use extracted requirements to filter
        match_results = self.matcher.match_candidates(jd)
        return {
            "ranked_candidates": match_results["top_matches"],
            "retrieved_candidates": match_results["top_matches"] # For simplicity
        }

    def node_generate_report(self, state: AgentState):
        logger.info("Node: Generating report")
        candidates = state["ranked_candidates"][:5]
        # Logic to generate a summary report
        report = {
            "summary": f"Found {len(state['ranked_candidates'])} potential matches.",
            "top_3": candidates[:3]
        }
        return {"final_report": report}

    def node_handle_feedback(self, state: AgentState):
        logger.info("Node: Handling human feedback")
        feedback = state.get("human_feedback", "")
        # Update JD or search criteria based on feedback
        # For now, we'll just append feedback to JD to influence next search
        new_jd = f"{state['job_description']}\n\nAdditional Feedback: {feedback}"
        return {"job_description": new_jd, "human_feedback": ""}

    # --- Conditional Logic ---

    def should_continue(self, state: AgentState):
        if state.get("human_feedback"):
            return "continue"
        return "end"

    def run(self, jd: str):
        """Execute the workflow."""
        initial_state = {
            "job_description": jd,
            "conversation_history": [],
            "requirements": {},
            "retrieved_candidates": [],
            "ranked_candidates": [],
            "comparison_results": "",
            "interview_questions": {},
            "human_feedback": "",
            "final_report": {}
        }
        return self.workflow.invoke(initial_state)
