from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class SearchResult:
    content: str
    source: str
    score: float


class KnowledgeBase:
    """Small local vector index using LangChain documents and free embeddings."""

    def __init__(self, knowledge_dir: Path, chunk_size: int = 900, chunk_overlap: int = 150):
        self.knowledge_dir = knowledge_dir
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.vectorizer = HashingVectorizer(
            n_features=4096,
            alternate_sign=False,
            norm="l2",
            stop_words="english",
        )
        self.documents: list[Document] = []
        self.matrix = None
        self.refresh()

    def refresh(self) -> None:
        raw_documents = self._load_documents()
        self.documents = self.splitter.split_documents(raw_documents)
        texts = [doc.page_content for doc in self.documents]
        self.matrix = self.vectorizer.transform(texts) if texts else None

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if not self.documents or self.matrix is None:
            return []

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        if not np.any(scores):
            return []

        top_indices = [index for index in scores.argsort()[::-1] if scores[int(index)] > 0][:k]
        results: list[SearchResult] = []
        for index in top_indices:
            doc = self.documents[int(index)]
            results.append(
                SearchResult(
                    content=doc.page_content,
                    source=str(doc.metadata.get("source", "knowledge_base")),
                    score=float(scores[int(index)]),
                )
            )
        return results

    def add_file(self, path: Path) -> None:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")
        self.refresh()

    def _load_documents(self) -> list[Document]:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        documents: list[Document] = []
        for path in sorted(self.knowledge_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            text = self._read_file(path)
            if text.strip():
                documents.append(
                    Document(page_content=text, metadata={"source": path.name})
                )
        return documents

    @staticmethod
    def _read_file(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        return path.read_text(encoding="utf-8", errors="ignore")
