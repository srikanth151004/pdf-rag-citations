"""Streamlit UI for PDF Question Answering with LangChain, FAISS, and Page Citations."""

from __future__ import annotations

import hashlib
import os

from dotenv import load_dotenv
import streamlit as st

from rag_pipeline import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TOP_K,
    AnswerResult,
    IndexedDocumentStats,
    answer_question,
    build_vector_store,
    chunk_documents,
    create_chat_model,
    create_embeddings,
    load_pdf_pages,
)

load_dotenv()

st.set_page_config(
    page_title="PDF Q&A with Page Citations",
    page_icon="📄",
    layout="wide",
)


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: dict[str, object] = {
        "vector_store": None,
        "doc_stats": None,
        "indexed_file_hash": None,
        "indexed_config": None,
        "messages": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_index() -> None:
    """Reset the indexed PDF, vector store, and chat history."""
    st.session_state["vector_store"] = None
    st.session_state["doc_stats"] = None
    st.session_state["indexed_file_hash"] = None
    st.session_state["indexed_config"] = None
    st.session_state["messages"] = []


def _index_pdf(
    pdf_bytes: bytes,
    filename: str,
    file_hash: str,
    api_key: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    base_url: str | None,
) -> None:
    """Load, chunk, embed, and store the uploaded PDF in FAISS."""
    with st.spinner(f"Processing '{filename}'..."):
        pages, total_pages = load_pdf_pages(pdf_bytes, filename)
        chunks = chunk_documents(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        embeddings = create_embeddings(
            api_key=api_key,
            model=embedding_model,
            base_url=base_url,
        )
        vector_store = build_vector_store(chunks, embeddings)

    st.session_state["vector_store"] = vector_store
    st.session_state["doc_stats"] = IndexedDocumentStats(
        filename=filename,
        total_pages=total_pages,
        non_empty_pages=len(pages),
        total_chunks=len(chunks),
    )
    st.session_state["indexed_file_hash"] = file_hash
    st.session_state["indexed_config"] = (
        embedding_model,
        chunk_size,
        chunk_overlap,
        base_url or "",
    )
    st.session_state["messages"] = []


def _render_citations(result: AnswerResult) -> None:
    """Render page citation summary and expandable retrieved PDF excerpts."""
    if result.cited_pages:
        pages_label = ", ".join(f"Page {p}" for p in result.cited_pages)
        st.caption(f"Cited pages: {pages_label}")
    elif result.retrieved_pages:
        pages_label = ", ".join(f"Page {p}" for p in result.retrieved_pages)
        st.caption(f"Retrieved context pages: {pages_label}")

    if not result.sources:
        return

    with st.expander(f"View Source Excerpts ({len(result.sources)})", expanded=False):
        for idx, source in enumerate(result.sources, start=1):
            st.markdown(
                f"**Excerpt {idx} — Page {source.page_number}** "
                f"(`{source.source}`, L2 distance: `{source.score:.4f}`)"
            )
            st.text(source.content)
            if idx < len(result.sources):
                st.divider()


def main() -> None:
    """Run the Streamlit PDF Q&A application."""
    _init_session_state()

    st.title("PDF Question Answering with Page Citations")
    st.markdown(
        "Upload a PDF document to split it into chunks, index embeddings with **FAISS**, "
        "and ask questions answered with **page-level citations**."
    )

    with st.sidebar:
        st.header("Configuration")
        env_api_key = os.getenv("OPENAI_API_KEY", "")
        api_key = st.text_input(
            "OpenAI API Key",
            value=env_api_key,
            type="password",
            help="Used for generating embeddings and chat answers. Never saved to disk.",
        )

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Select a text-based PDF file to index and query.",
        )

        with st.expander("Advanced Settings", expanded=False):
            chat_model = st.text_input("Chat Model", value=DEFAULT_CHAT_MODEL)
            embedding_model = st.text_input(
                "Embedding Model", value=DEFAULT_EMBEDDING_MODEL
            )
            chunk_size = st.slider(
                "Chunk Size (characters)",
                min_value=200,
                max_value=4000,
                value=DEFAULT_CHUNK_SIZE,
                step=100,
            )
            max_overlap = max(0, chunk_size - 50)
            chunk_overlap = st.slider(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=min(1000, max_overlap),
                value=min(DEFAULT_CHUNK_OVERLAP, max_overlap),
                step=50,
            )
            top_k = st.slider(
                "Retrieved Chunks (Top-K)",
                min_value=1,
                max_value=10,
                value=DEFAULT_TOP_K,
            )
            base_url = st.text_input(
                "Custom Base URL (optional)",
                value=os.getenv("OPENAI_BASE_URL", ""),
                placeholder="https://api.openai.com/v1",
                help="Optional OpenAI-compatible endpoint (e.g., Ollama, LM Studio, OpenRouter).",
            )

        current_config = (
            embedding_model,
            chunk_size,
            chunk_overlap,
            base_url.strip(),
        )

        if uploaded_file is not None:
            pdf_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(pdf_bytes).hexdigest()

            is_new_file = st.session_state["indexed_file_hash"] != file_hash
            config_changed = (
                st.session_state["indexed_file_hash"] == file_hash
                and st.session_state["indexed_config"] != current_config
            )

            if is_new_file:
                if api_key.strip():
                    try:
                        _index_pdf(
                            pdf_bytes=pdf_bytes,
                            filename=uploaded_file.name,
                            file_hash=file_hash,
                            api_key=api_key,
                            embedding_model=embedding_model,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            base_url=base_url,
                        )
                        st.success(f"Indexed '{uploaded_file.name}' successfully.")
                    except Exception as exc:
                        _clear_index()
                        st.error(f"Failed to index PDF: {exc}")
                else:
                    st.warning("Enter your OpenAI API Key above to index the PDF.")
            elif config_changed:
                st.info("Chunking or embedding settings changed.")
                if st.button("Rebuild Index", use_container_width=True, type="primary"):
                    if not api_key.strip():
                        st.warning("Enter your OpenAI API Key first.")
                    else:
                        try:
                            _index_pdf(
                                pdf_bytes=pdf_bytes,
                                filename=uploaded_file.name,
                                file_hash=file_hash,
                                api_key=api_key,
                                embedding_model=embedding_model,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                                base_url=base_url,
                            )
                            st.success("Index rebuilt successfully.")
                        except Exception as exc:
                            st.error(f"Failed to rebuild index: {exc}")
        elif st.session_state["vector_store"] is not None:
            _clear_index()

        doc_stats: IndexedDocumentStats | None = st.session_state["doc_stats"]
        if doc_stats is not None:
            st.divider()
            st.subheader("Indexed Document")
            st.caption(f"File: **{doc_stats.filename}**")
            col1, col2 = st.columns(2)
            col1.metric("Pages (with text)", f"{doc_stats.non_empty_pages}/{doc_stats.total_pages}")
            col2.metric("Chunks", doc_stats.total_chunks)

            if st.button("Clear Chat History", use_container_width=True):
                st.session_state["messages"] = []
                st.rerun()

    if st.session_state["vector_store"] is None:
        st.info("Upload a PDF and provide an API key in the sidebar to begin asking questions.")
        return

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "result" in message:
                _render_citations(message["result"])

    prompt = st.chat_input("Ask a question about your PDF...")
    if not prompt:
        return

    if not api_key.strip():
        st.error("Please enter your OpenAI API Key in the sidebar before asking a question.")
        return

    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating cited answer..."):
            try:
                llm = create_chat_model(
                    api_key=api_key,
                    model=chat_model,
                    base_url=base_url,
                    temperature=0.0,
                )
                result = answer_question(
                    question=prompt,
                    vector_store=st.session_state["vector_store"],
                    llm=llm,
                    top_k=top_k,
                )
                st.markdown(result.answer)
                _render_citations(result)
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "result": result,
                    }
                )
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")


if __name__ == "__main__":
    main()
