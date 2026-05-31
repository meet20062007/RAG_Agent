from langchain_core.prompts import ChatPromptTemplate

from .config import Settings


class LLMService:
    """Gemini-backed service with a zero-key local fallback."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._llm = None
        if settings.has_gemini_key:
            from langchain_google_genai import ChatGoogleGenerativeAI

            self._llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key=settings.gemini_api_key,
                temperature=0.3,
            )

    @property
    def is_live(self) -> bool:
        return self._llm is not None

    def generate(self, system: str, user: str, fallback: str) -> str:
        if not self._llm:
            return fallback

        prompt = ChatPromptTemplate.from_messages(
            [("system", system), ("human", "{input}")]
        )
        chain = prompt | self._llm
        response = chain.invoke({"input": user})
        return str(response.content).strip()
