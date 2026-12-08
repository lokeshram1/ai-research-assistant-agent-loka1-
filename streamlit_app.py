"""Professional Streamlit interface for the local AI Research Assistant."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from app.services.document_ingestion import DocumentIngestionService
from app.services.llm_service import LLMError
from app.services.openai_configuration import (
    SUPPORTED_TEXT_MODELS,
    resolve_model,
    test_openai_connection,
)
from app.ui.presentation import build_answer_display
from app.ui.workflows import (
    NoDocumentsAvailableError,
    build_request_workflow,
    clear_api_key,
    clear_chat_history,
    submit_question,
)


@st.cache_resource
def get_ingestion_service() -> DocumentIngestionService:
    """Reuse local embedding and Chroma clients; no API credentials are held here."""
    return DocumentIngestionService()


def _clear_connection_status() -> None:
    """Invalidate status whenever the key or model input changes."""
    st.session_state.pop("connection_status", None)


def _model_selection() -> str:
    """Render a verified model menu with a manual model-ID option."""
    environment_model = resolve_model(None)
    options = [*SUPPORTED_TEXT_MODELS, "Custom model ID"]
    default = environment_model if environment_model in SUPPORTED_TEXT_MODELS else "Custom model ID"
    choice = st.sidebar.selectbox(
        "Responses model",
        options,
        index=options.index(default),
        key="openai_model_choice",
        on_change=_clear_connection_status,
        help="Choose a verified text model or enter a model ID supported by your account.",
    )
    if choice == "Custom model ID":
        return st.sidebar.text_input(
            "Model ID",
            value=environment_model,
            key="openai_custom_model",
            on_change=_clear_connection_status,
            help="Custom IDs are checked when you test the connection or submit a question.",
        ).strip() or environment_model
    return choice


def _render_configuration() -> tuple[str, str]:
    """Render local-only API settings and return the active key/model selection."""
    st.sidebar.header("OpenAI configuration")
    key_state_name = "openai_key_input"
    if key_state_name not in st.session_state:
        st.session_state[key_state_name] = ""
    if st.sidebar.button("Clear API Key", key="clear_api_key"):
        clear_api_key(st.session_state)

    api_key = st.sidebar.text_input(
        "API key (optional if configured in .env)",
        type="password",
        key=key_state_name,
        on_change=_clear_connection_status,
        help="Held only in this active Streamlit session. It is never written to disk or a database.",
    )
    model = _model_selection()
    st.sidebar.caption(
        "A key entered here is used for requests in this session. If blank, OPENAI_API_KEY is used."
    )

    if st.sidebar.button("Test Connection", type="primary", key="test_openai_connection"):
        try:
            with st.spinner("Testing the selected model…"):
                test_openai_connection(api_key, model)
            st.session_state["connection_status"] = (True, "OpenAI connection succeeded.")
        except LLMError as exc:
            st.session_state["connection_status"] = (False, str(exc))
        except Exception:
            st.session_state["connection_status"] = (
                False,
                "The selected model could not be reached. Check the model ID and try again.",
            )

    connection_status = st.session_state.get("connection_status")
    if connection_status:
        success, message = connection_status
        if success:
            st.sidebar.success(message)
        else:
            st.sidebar.error(message)

    return api_key, model


def _render_document_management(service: DocumentIngestionService) -> None:
    """Show upload outcomes, indexed PDF summaries, and safe deletion controls."""
    st.subheader("Document library")
    uploads = st.file_uploader(
        "Choose research PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        max_upload_size=20,
        key="research_pdf_uploads",
        help="Up to 10 PDFs, with a 20 MB limit per PDF.",
    )
    if st.button("Index PDFs", type="primary", disabled=not uploads, key="index_pdfs"):
        st.session_state.pop("last_ingestion", None)
        try:
            with st.spinner("Extracting, chunking, embedding, and indexing PDFs…"):
                st.session_state["last_ingestion"] = service.ingest_uploads(uploads)
        except Exception:
            st.error("The upload batch could not be processed. Check the files and try again.")

    outcome = st.session_state.get("last_ingestion")
    if outcome:
        for success in outcome.successes:
            st.success(
                f"Indexed **{success.filename}** · {success.page_count} pages · "
                f"{success.chunk_count} chunks"
            )
        for error in outcome.errors:
            st.error(f"**{error.filename}** ({error.code}): {error.message}")

    try:
        documents = service.list_documents()
    except Exception:
        st.error("The indexed document list could not be loaded.")
        return

    if not documents:
        st.info("No indexed PDFs yet. Upload a PDF to build your research library.")
        return

    pending_id = st.session_state.get("pending_delete_document_id")
    for index, document in enumerate(documents):
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"**{document.filename}**")
                st.caption(f"{document.page_count} pages · {document.chunk_count} indexed chunks")
                if not document.deletable:
                    st.caption("This older record has no reliable document ID, so deletion is disabled.")
            with right:
                if document.deletable and document.document_id:
                    if st.button("Delete", key=f"delete_{document.document_id}"):
                        st.session_state["pending_delete_document_id"] = document.document_id
                        st.session_state["pending_delete_filename"] = document.filename

    pending_id = st.session_state.get("pending_delete_document_id")
    if pending_id:
        filename = st.session_state.get("pending_delete_filename", "this PDF")
        st.warning(f"Delete **{filename}** and all of its indexed chunks?")
        confirm, cancel = st.columns(2)
        with confirm:
            if st.button("Confirm deletion", type="primary", key="confirm_document_deletion"):
                try:
                    deleted = service.delete_document(pending_id)
                    st.session_state.pop("pending_delete_document_id", None)
                    st.session_state.pop("pending_delete_filename", None)
                    st.success(f"Deleted {deleted} indexed chunks.")
                    st.rerun()
                except Exception:
                    st.error("The document could not be deleted. No other documents were changed.")
        with cancel:
            if st.button("Cancel", key="cancel_document_deletion"):
                st.session_state.pop("pending_delete_document_id", None)
                st.session_state.pop("pending_delete_filename", None)
                st.rerun()


def _render_assistant_message(message: dict[str, Any]) -> None:
    """Display an assistant response with source and verification details."""
    st.markdown(message["content"])
    verification = message.get("verification")
    if verification:
        status = verification["status"].replace("_", " ").title()
        if verification["status"] == "verified":
            st.success(f"Citation references: {status}")
        elif verification["status"] == "not_applicable":
            st.info(f"Citation references: {status}. {verification['explanation']}")
        else:
            st.warning(f"Citation references: {status}. {verification['explanation']}")
        for invalid in verification["invalid_citations"]:
            citation = invalid["citation"]
            st.error(
                f"Invalid reference: {citation['filename']}, page {citation['page_number']}, "
                f"chunks {citation['chunk_indices']} — {invalid['reason']}"
            )
        for missing in verification["missing_citations"]:
            st.warning(
                f"Missing reference: {missing['filename']}, page {missing['page_number']}, "
                f"chunks {missing['chunk_indices']}"
            )

    sources = message.get("sources", [])
    if sources:
        with st.expander("Sources", expanded=True):
            for source in sources:
                st.markdown(
                    f"- **{source['filename']}** · page {source['page_number']} · "
                    f"chunk(s) {', '.join(map(str, source['chunk_indices']))}"
                )
    elif verification and verification["status"] == "not_applicable":
        st.info("The indexed documents did not provide relevant context for this question.")


def render() -> None:
    """Render a local, single-user research assistant with settings and chat."""
    st.set_page_config(page_title="AI Research Assistant", page_icon="📚", layout="wide")
    st.title("AI Research Assistant")
    st.caption("A private local workspace for grounded research across your PDFs.")
    api_key, model = _render_configuration()

    try:
        ingestion_service = get_ingestion_service()
    except Exception:
        ingestion_service = None

    library_tab, research_tab = st.tabs(["Document library", "Research chat"])
    with library_tab:
        if ingestion_service is None:
            st.error("The document index could not be opened. Check local storage configuration.")
        else:
            _render_document_management(ingestion_service)

    with research_tab:
        st.subheader("Research chat")
        if "chat_messages" not in st.session_state:
            st.session_state["chat_messages"] = []
        if st.button("Clear Chat", key="clear_chat"):
            clear_chat_history(st.session_state)
            st.rerun()

        for message in st.session_state["chat_messages"]:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    _render_assistant_message(message)
                else:
                    st.markdown(message["content"])

        question = st.chat_input("Ask a question about your indexed research PDFs")
        if question is not None:
            if not question.strip():
                st.error("Enter a research question before submitting.")
            elif ingestion_service is None:
                st.error("The document index is unavailable. Try again after checking local storage.")
            else:
                try:
                    chunk_count = ingestion_service.count_chunks()
                    if chunk_count < 1:
                        raise NoDocumentsAvailableError("Upload and index at least one PDF first.")
                    history = st.session_state["chat_messages"]
                    with st.spinner("Searching your documents and preparing a grounded answer…"):
                        graph = build_request_workflow(api_key, model)
                        state = submit_question(question, chunk_count, graph, history)
                    displayed = build_answer_display(state)
                    st.session_state["chat_messages"].append(
                        {"role": "user", "content": question.strip()}
                    )
                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": displayed["answer"],
                            "sources": displayed["sources"],
                            "verification": displayed["verification"],
                        }
                    )
                    st.rerun()
                except NoDocumentsAvailableError as exc:
                    st.info(str(exc))
                except LLMError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("The question could not be answered. Check your model settings and try again.")


render()
