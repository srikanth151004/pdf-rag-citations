"""Core RAG pipeline for PDF ingestion, chunking, FAISS indexing, and cited Q&A."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import tempfile
from typing import Any, Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 4

RAG_SYSTEM_PROMPT = """You are a helpful document assistant answering questions strictly from the provided PDF excerpts.

Rules:
1. Base your answer ONLY on the context excerpts below. Do not use outside knowledge.
2. Cite page numbers inline using the exact format [Page X] (or [Page X, Page Y] for multiple pages) for every factual claim.
3. If the context does not contain enough information to answer the question, clearly state that the uploaded PDF does not provide that information.
4. Keep the answer concise, accurate, and well-structured."""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        (
            "human",
            "Context excerpts from the PDF:\n\n{context}\n\nQuestion: {question}",
        ),
    ]
)

_PAGE_CITATION_PATTERN = re.compile(r"\bPage\s+(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SourceChunk:
    """A retrieved PDF chunk with normalized citation metadata."""

    page_number: int
    content: str
    score: float
    source: str
    start_index: int | None = None


@dataclass(frozen=True)
class AnswerResult:
    """Grounded answer accompanied by retrieved sources and cited page numbers."""

    answer: str
    sources: list[SourceChunk]
    cited_pages: list[int]

    @property
    def retrieved_pages(self) -> list[int]:
        """Return sorted unique page numbers from all retrieved chunks."""
        return sorted({chunk.page_number for chunk in self.sources})


@dataclass(frozen=True)
class IndexedDocumentStats:
    """Summary metrics for an indexed PDF."""

    filename: str
    total_pages: int
    non_empty_pages: int
    total_chunks: int


def load_pdf_pages(pdf_bytes: bytes, filename: str) -> tuple[list[Document], int]:
    """Load a PDF from raw bytes and return non-empty page Documents plus total page count."""
    if not pdf_bytes:
        raise ValueError("The uploaded PDF file is empty.")

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf_bytes)
            temp_path = tmp_file.name

        loader = PyPDFLoader(temp_path)
        raw_pages = loader.load()
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    total_pages = len(raw_pages)
    if total_pages == 0:
        raise ValueError("No pages were found in the uploaded PDF.")

    non_empty_pages: list[Document] = []
    for index, doc in enumerate(raw_pages):
        text = doc.page_content.strip()
        if not text:
            continue

        raw_page_index = doc.metadata.get("page", index)
        try:
            page_number = int(raw_page_index) + 1
        except (TypeError, ValueError):
            page_number = index + 1

        metadata = dict(doc.metadata)
        metadata["page_number"] = page_number
        metadata["source"] = filename
        non_empty_pages.append(Document(page_content=text, metadata=metadata))

    if not non_empty_pages:
        raise ValueError(
            "No extractable text was found in this PDF. "
            "If it is a scanned document or image-only PDF, please run OCR first."
        )

    return non_empty_pages, total_pages


def chunk_documents(
    documents: Iterable[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split page documents into overlapping chunks while preserving page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    doc_list = list(documents)
    if not doc_list:
        raise ValueError("Cannot chunk an empty list of documents.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(doc_list)
    if not chunks:
        raise ValueError("Text splitting produced no chunks.")
    return chunks


def create_embeddings(
    api_key: str,
    model: str = DEFAULT_EMBEDDING_MODEL,
    base_url: str | None = None,
) -> OpenAIEmbeddings:
    """Create an OpenAI (or OpenAI-compatible) embeddings client."""
    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ValueError("An API key is required to generate embeddings.")

    kwargs: dict[str, Any] = {"model": model, "api_key": cleaned_key}
    if base_url and base_url.strip():
        kwargs["base_url"] = base_url.strip()
    return OpenAIEmbeddings(**kwargs)


def create_chat_model(
    api_key: str,
    model: str = DEFAULT_CHAT_MODEL,
    base_url: str | None = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Create an OpenAI (or OpenAI-compatible) chat model client."""
    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ValueError("An API key is required to answer questions.")

    kwargs: dict[str, Any] = {
        "model": model,
        "api_key": cleaned_key,
        "temperature": temperature,
    }
    if base_url and base_url.strip():
        kwargs["base_url"] = base_url.strip()
    return ChatOpenAI(**kwargs)


def build_vector_store(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    """Embed text chunks and index them in an in-memory FAISS vector store."""
    if not chunks:
        raise ValueError("Cannot build a FAISS index from empty chunks.")
    return FAISS.from_documents(chunks, embeddings)


def _resolve_page_number(doc: Document) -> int:
    """Resolve a 1-based page number from document metadata."""
    if "page_number" in doc.metadata:
        try:
            return int(doc.metadata["page_number"])
        except (TypeError, ValueError):
            pass
    if "page" in doc.metadata:
        try:
            return int(doc.metadata["page"]) + 1
        except (TypeError, ValueError):
            pass
    return 1


def format_context(
    docs_with_scores: list[tuple[Document, float]],
) -> tuple[str, list[SourceChunk]]:
    """Format retrieved chunks for prompting and build structured SourceChunk objects."""
    context_blocks: list[str] = []
    sources: list[SourceChunk] = []

    for idx, (doc, score) in enumerate(docs_with_scores, start=1):
        page_number = _resolve_page_number(doc)
        source_name = str(doc.metadata.get("source", "uploaded.pdf"))
        start_index_raw = doc.metadata.get("start_index")
        start_index = int(start_index_raw) if isinstance(start_index_raw, int) else None

        cleaned_text = doc.page_content.strip()
        context_blocks.append(f"[Excerpt {idx} | Page {page_number}]\n{cleaned_text}")
        sources.append(
            SourceChunk(
                page_number=page_number,
                content=cleaned_text,
                score=float(score),
                source=source_name,
                start_index=start_index,
            )
        )

    return "\n\n---\n\n".join(context_blocks), sources


def extract_cited_pages(answer: str, sources: list[SourceChunk]) -> list[int]:
    """Extract sorted unique page numbers explicitly cited in the LLM answer."""
    valid_pages = {source.page_number for source in sources}
    mentioned = {int(match) for match in _PAGE_CITATION_PATTERN.findall(answer)}
    if valid_pages:
        mentioned = mentioned & valid_pages
    return sorted(mentioned)


def answer_question(
    question: str,
    vector_store: FAISS,
    llm: BaseChatModel | Runnable[Any, Any],
    top_k: int = DEFAULT_TOP_K,
) -> AnswerResult:
    """Retrieve top-k chunks from FAISS and generate a grounded answer with page citations."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Please enter a non-empty question.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    docs_with_scores = vector_store.similarity_search_with_score(cleaned_question, k=top_k)
    if not docs_with_scores:
        return AnswerResult(
            answer="No relevant content was found in the indexed PDF.",
            sources=[],
            cited_pages=[],
        )

    context_text, sources = format_context(docs_with_scores)
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer_text = chain.invoke({"context": context_text, "question": cleaned_question}).strip()
    cited_pages = extract_cited_pages(answer_text, sources)

    return AnswerResult(
        answer=answer_text,
        sources=sources,
        cited_pages=cited_pages,
    )
