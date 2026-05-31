from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from .agents import ContentAgent, EmailAgent, RagAgent
from .config import get_settings
from .email_service import EmailService
from .knowledge_base import KnowledgeBase
from .llm import LLMService


class PipelineState(TypedDict, total=False):
    query: str
    recipient: str
    content_type: str
    rag: dict
    content: dict
    email: dict


class AgentPipeline:
    def __init__(self):
        settings = get_settings()
        llm = LLMService(settings)
        knowledge_base = KnowledgeBase(settings.knowledge_dir)
        email_service = EmailService(settings)

        self.knowledge_base = knowledge_base
        self.rag_agent = RagAgent(knowledge_base, llm)
        self.content_agent = ContentAgent(llm)
        self.email_agent = EmailAgent(llm, email_service)
        self.graph = self._build_graph()

    def refresh_knowledge_base(self) -> None:
        self.knowledge_base.refresh()

    def run_rag(self, query: str) -> dict:
        return self.rag_agent.run(query)

    def run_content(self, factual_summary: str, content_type: str = "executive report") -> dict:
        return self.content_agent.run(factual_summary, content_type)

    def run_email(self, content: str, recipient: str) -> dict:
        return self.email_agent.run(content, recipient)

    def run_pipeline(
        self,
        query: str,
        recipient: str,
        content_type: str = "executive report",
    ) -> PipelineState:
        return self.graph.invoke(
            {"query": query, "recipient": recipient, "content_type": content_type}
        )

    def _build_graph(self):
        graph = StateGraph(PipelineState)
        graph.add_node("rag_agent", self._rag_node)
        graph.add_node("content_agent", self._content_node)
        graph.add_node("email_agent", self._email_node)

        graph.set_entry_point("rag_agent")
        graph.add_edge("rag_agent", "content_agent")
        graph.add_edge("content_agent", "email_agent")
        graph.add_edge("email_agent", END)
        return graph.compile()

    def _rag_node(self, state: PipelineState) -> PipelineState:
        return {"rag": self.rag_agent.run(state["query"])}

    def _content_node(self, state: PipelineState) -> PipelineState:
        return {
            "content": self.content_agent.run(
                state["rag"]["answer"],
                state.get("content_type", "executive report"),
            )
        }

    def _email_node(self, state: PipelineState) -> PipelineState:
        return {
            "email": self.email_agent.run(
                state["content"]["content"],
                state["recipient"],
            )
        }
