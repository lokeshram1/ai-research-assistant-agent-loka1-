"""Streamlit interface for uploading research PDFs and asking questions."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.agent.rag_graph import build_rag_graph
from app.services.document_ingestion import DocumentIngestionService
from app.services.llm_service import LLMError
from app.ui.presentation import build_answer_display
from app.ui.workflows import NoDocumentsAvailableError, submit_question


@st.cache_resource
def get_ingestion_service() -> DocumentIngestionService:
    """Reuse the embedding model and persistent vector-store client per process."""
    return DocumentIngestionService()


@st.cache_resource
def get_rag_workflow() -> Any:
    """Compile one reusable graph, constructed only when a question is submitted."""
    return build_rag_graph()


def render() -> None:
    """Render the complete research assistant experience."""
    st.set_page_config(page_title="AI Research Assistant", page_icon="📚", layout="wide")
    st.title("AI Research Assistant")
    st.caption("Search your research PDFs and get answers grounded in their contents.")

    st.header("1. Add research PDFs")
    uploads = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        max_upload_size=20,
        key="research_pdf_uploads",
    )
    if st.button("Process PDFs", type="primary", disabled=not uploads):
        try:
            with st.spinner("Extracting, chunking, and indexing your PDFs…"):
                result = get_ingestion_service().ingest_uploads(uploads)
            st.session_state["last_ingestion"] = result
        except Exception:
            st.error("The upload batch could not be processed. Check the files and try again.")

    last_ingestion = st.session_state.get("last_ingestion")
    if last_ingestion is not None:
        for item in last_ingestion.successes:
            st.success(
                f"{item.filename}: indexed {item.page_count} pages into {item.chunk_count} chunks."
            )
        for item in last_ingestion.errors:
            st.error(f"{item.filename} ({item.code}): {item.message}")

    st.divider()
    st.header("2. Ask a research question")
    with st.form("research_question_form"):
        question = st.text_area(
            "Question",
            placeholder="What do the uploaded studies say about…?",
            height=100,
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted:
        st.session_state.pop("last_answer", None)
        if not question.strip():
            st.error("Enter a research question before submitting.")
        else:
            try:
                ingestion_service = get_ingestion_service()
                chunk_count = ingestion_service.count_chunks()
                if chunk_count < 1:
                    raise NoDocumentsAvailableError("Upload and process at least one PDF first.")
                with st.spinner("Searching your documents and preparing an answer…"):
                    state = submit_question(
                        question,
                        chunk_count,
                        get_rag_workflow(),
                    )
                st.session_state["last_answer"] = build_answer_display(state)
            except NoDocumentsAvailableError as exc:
                st.error(str(exc))
            except LLMError as exc:
                st.error(str(exc))
            except Exception:
                st.error("The question could not be answered right now. Please try again.")

    answer_data = st.session_state.get("last_answer")
    if answer_data:
        st.subheader("Answer")
        st.markdown(answer_data["answer"])

        verification = answer_data.get("verification")
        if verification:
            status = verification["status"].replace("_", " ").title()
            if verification["status"] == "verified":
                st.success(f"Citation references: {status}")
            elif verification["status"] == "not_applicable":
                st.info(f"Citation references: {status}. {verification['explanation']}")
            else:
                st.warning(f"Citation references: {status}. {verification['explanation']}")
            for invalid in verification["invalid_citations"]:
                cited = invalid["citation"]
                st.error(
                    f"Invalid reference: {cited['filename']}, page {cited['page_number']}, "
                    f"chunks {cited['chunk_indices']} — {invalid['reason']}"
                )
            for missing in verification["missing_citations"]:
                st.warning(
                    f"Missing reference: {missing['filename']}, page {missing['page_number']}, "
                    f"chunks {missing['chunk_indices']}"
                )

        if answer_data["sources"]:
            st.subheader("Sources")
            for source in answer_data["sources"]:
                st.markdown(
                    f"- **{source['filename']}** — page {source['page_number']}; "
                    f"chunk(s): {', '.join(map(str, source['chunk_indices']))}"
                )
        else:
            st.caption("No document sources were retrieved for this answer.")


render()
