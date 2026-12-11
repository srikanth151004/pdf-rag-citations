"""Unit tests for the PDF RAG pipeline (offline, no API key required)."""

from __future__ import annotations

import unittest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from rag_pipeline import (
    answer_question,
    build_vector_store,
    chunk_documents,
    extract_cited_pages,
    format_context,
    load_pdf_pages,
)


class _KeywordEmbeddings(Embeddings):
    """Deterministic lightweight embeddings for testing FAISS retrieval."""

    _vocab = ("budget", "revenue", "architecture", "faiss", "security", "timeline")

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(word)) + 0.01 for word in self._vocab]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class RagPipelineTests(unittest.TestCase):
    def test_load_pdf_pages_rejects_empty_bytes(self) -> None:
        with self.assertRaises(ValueError):
            load_pdf_pages(b"", "empty.pdf")

    def test_chunk_documents_preserves_page_metadata(self) -> None:
        docs = [
            Document(
                page_content="A" * 120 + " " + "B" * 120,
                metadata={"page_number": 3, "source": "sample.pdf"},
            )
        ]
        chunks = chunk_documents(docs, chunk_size=150, chunk_overlap=20)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertEqual(chunk.metadata["page_number"], 3)
            self.assertEqual(chunk.metadata["source"], "sample.pdf")

    def test_chunk_documents_validates_parameters(self) -> None:
        doc = [Document(page_content="hello world", metadata={"page_number": 1})]
        with self.assertRaises(ValueError):
            chunk_documents(doc, chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            chunk_documents(doc, chunk_size=100, chunk_overlap=100)

    def test_format_context_and_extract_cited_pages(self) -> None:
        docs_with_scores = [
            (
                Document(
                    page_content="Revenue grew 20% in Q4.",
                    metadata={"page": 1, "source": "report.pdf", "start_index": 0},
                ),
                0.12,
            ),
            (
                Document(
                    page_content="Security audit passed.",
                    metadata={"page_number": 4, "source": "report.pdf", "start_index": 42},
                ),
                0.45,
            ),
        ]
        context, sources = format_context(docs_with_scores)
        self.assertIn("[Excerpt 1 | Page 2]", context)
        self.assertIn("[Excerpt 2 | Page 4]", context)
        self.assertEqual([s.page_number for s in sources], [2, 4])

        cited = extract_cited_pages(
            "Revenue grew 20% [Page 2]. Also note Page 99 is unrelated.",
            sources,
        )
        self.assertEqual(cited, [2])

    def test_answer_question_end_to_end_with_faiss(self) -> None:
        chunks = [
            Document(
                page_content="The FAISS index stores chunk embeddings for fast similarity search.",
                metadata={"page_number": 2, "source": "guide.pdf"},
            ),
            Document(
                page_content="Quarterly budget and revenue projections are listed here.",
                metadata={"page_number": 5, "source": "guide.pdf"},
            ),
        ]
        vector_store = build_vector_store(chunks, _KeywordEmbeddings())
        fake_llm = RunnableLambda(
            lambda _: "FAISS stores chunk embeddings for fast retrieval [Page 2]."
        )

        result = answer_question(
            question="How does FAISS store embeddings?",
            vector_store=vector_store,
            llm=fake_llm,
            top_k=2,
        )

        self.assertIn("[Page 2]", result.answer)
        self.assertEqual(result.cited_pages, [2])
        self.assertEqual(len(result.sources), 2)
        self.assertEqual(result.sources[0].page_number, 2)


if __name__ == "__main__":
    unittest.main()
