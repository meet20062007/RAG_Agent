from __future__ import annotations

import re
from dataclasses import asdict

from .email_service import EmailService
from .knowledge_base import KnowledgeBase, SearchResult
from .llm import LLMService


class RagAgent:
    def __init__(self, knowledge_base: KnowledgeBase, llm: LLMService):
        self.knowledge_base = knowledge_base
        self.llm = llm

    def run(self, query: str) -> dict:
        results = self.knowledge_base.search(query)
        context = self._format_context(results)
        fallback = self._fallback_answer(query, results)

        if not results:
            return {
                "answer": (
                    "I could not find relevant information in the knowledge base. "
                    "Please upload or add source documents first."
                ),
                "sources": [],
                "used_live_llm": self.llm.is_live,
            }

        answer = self.llm.generate(
            system=(
                "You are the RAG research agent. Answer only from the supplied "
                "knowledge-base context. Be concise, factual, and mention uncertainty."
            ),
            user=f"Question: {query}\n\nKnowledge-base context:\n{context}",
            fallback=fallback,
        )
        return {
            "answer": answer,
            "sources": [asdict(result) for result in results],
            "used_live_llm": self.llm.is_live,
        }

    @staticmethod
    def _format_context(results: list[SearchResult]) -> str:
        return "\n\n".join(
            f"Source: {result.source} | Score: {result.score:.3f}\n{result.content}"
            for result in results
        )

    @staticmethod
    def _fallback_answer(query: str, results: list[SearchResult]) -> str:
        joined = " ".join(result.content.strip() for result in results)
        sentences = re.split(r"(?<=[.!?])\s+", joined)
        important = [sentence for sentence in sentences if sentence.strip()]
        summary = " ".join(important[:8]).strip()
        return (
            f"Based on the local knowledge base, here is the most relevant information "
            f"for '{query}': {summary}"
        )


class ContentAgent:
    def __init__(self, llm: LLMService):
        self.llm = llm

    def run(self, factual_summary: str, content_type: str = "executive report") -> dict:
        fallback = (
            f"# {content_type.title()}\n\n"
            f"## Key Findings\n{factual_summary}\n\n"
            "## Recommended Next Step\nReview the source documents, validate the numbers, "
            "and decide what action should be taken based on the evidence."
        )
        content = self.llm.generate(
            system=(
                "You are the Content Agent, a precise technical writer. Transform factual "
                "research into polished, structured content without inventing facts."
            ),
            user=f"Content type: {content_type}\n\nFacts:\n{factual_summary}",
            fallback=fallback,
        )
        return {"content": content, "content_type": content_type, "used_live_llm": self.llm.is_live}


class EmailAgent:
    def __init__(self, llm: LLMService, email_service: EmailService):
        self.llm = llm
        self.email_service = email_service

    def run(self, content: str, recipient: str) -> dict:
        fallback_subject = self._fallback_subject(content)
        fallback_body = (
            "Hello,\n\n"
            "Please find the generated content below.\n\n"
            f"{content}\n\n"
            "Regards,\nPhase A AI Agent Pipeline"
        )
        email_text = self.llm.generate(
            system=(
                "You are the Email Agent. Create a professional email. Return the subject "
                "on the first line as 'Subject: ...', then the body."
            ),
            user=f"Recipient: {recipient}\n\nContent to send:\n{content}",
            fallback=f"Subject: {fallback_subject}\n\n{fallback_body}",
        )
        subject, body = self._parse_email(email_text, fallback_subject)
        delivery = self.email_service.deliver(recipient, subject, body)
        return {
            "subject": subject,
            "body": body,
            "delivery": asdict(delivery),
            "used_live_llm": self.llm.is_live,
        }

    @staticmethod
    def _fallback_subject(content: str) -> str:
        first_line = next((line.strip("# ").strip() for line in content.splitlines() if line.strip()), "")
        return first_line[:70] or "Generated Research Summary"

    @staticmethod
    def _parse_email(email_text: str, fallback_subject: str) -> tuple[str, str]:
        lines = email_text.strip().splitlines()
        if lines and lines[0].lower().startswith("subject:"):
            subject = lines[0].split(":", 1)[1].strip() or fallback_subject
            body = "\n".join(lines[1:]).strip()
            return subject, body
        return fallback_subject, email_text.strip()
