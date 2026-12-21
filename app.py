from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import GEMINI_API_KEY, GEMINI_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
from src.chunking import chunk_pages
from src.document_extraction import extract_document_summary
from src.embeddings import embed_texts, load_embedding_model
from src.evaluation import EVALUATION_TESTS, run_evaluation
from src.gemini_client import GeminiClient
from src.ingestion import ingest_documents
from src.rag_pipeline import RAGPipeline
from src.vector_store import FaissVectorStore


st.set_page_config(
    page_title="Enterprise Document Intelligence",
    page_icon="D",
    layout="wide",
)

st.markdown("""
<style>
.stApp { background: #f7f9fc; }
[data-testid="stSidebar"] { background: #111827; }
[data-testid="stSidebar"] * { color: #e5e7eb; }
.answer { background: white; border-left: 4px solid #2563eb; padding: 16px; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


def initialize_state():
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("query_count", 0)
    st.session_state.setdefault("latencies", [])
    st.session_state.setdefault("pages", [])
    st.session_state.setdefault("summaries", {})
    st.session_state.setdefault("evaluation", None)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_embedding_model()


@st.cache_resource(show_spinner=False)
def make_initial_index():
    model = get_model()
    pdf_files = sorted((PROJECT_ROOT / "data" / "sample_documents").glob("*.pdf"))
    pages = ingest_documents(pdf_files)
    chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
    embeddings = embed_texts([chunk["content"] for chunk in chunks], model)
    store = FaissVectorStore(384)
    store.rebuild(chunks, embeddings)
    return store, pages


initialize_state()
model = get_model()

if "store" not in st.session_state:
    st.session_state.store, st.session_state.pages = make_initial_index()

store = st.session_state.store
gemini = GeminiClient()
rag = RAGPipeline(store, model, gemini)


def document_names():
    return sorted({page["document_name"] for page in st.session_state.pages})


def show_document_rows():
    names = document_names()
    rows = []
    for name in names:
        pages = [page for page in st.session_state.pages if page["document_name"] == name]
        chunks = [chunk for chunk in store.chunks if chunk["document_name"] == name]
        rows.append({
            "Document": name,
            "Pages": len(pages),
            "Chunks": len(chunks),
            "Status": "Indexed",
        })
    return rows


with st.sidebar:
    st.title("DocIntel")
    st.caption("Enterprise Document Intelligence")
    st.divider()

    page_name = st.radio(
        "Navigation",
        ["Overview", "RAG Chat", "Mini Evaluation"],
        label_visibility="collapsed",
    )

    st.divider()
    st.write("**Index status**")
    st.write(f"{len(document_names())} documents")
    st.write(f"{store.chunk_count} chunks")

    if GEMINI_API_KEY:
        st.success("Gemini API key configured")
    else:
        st.error("Gemini API key missing")
        st.caption("Create .env or configure Streamlit Secrets.")
    st.caption(f"Model: {GEMINI_MODEL}")

    st.divider()
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process PDFs", type="primary", use_container_width=True):
        processed = 0
        upload_folder = PROJECT_ROOT / "data" / "uploads"
        upload_folder.mkdir(parents=True, exist_ok=True)

        for uploaded in uploaded_files or []:
            if uploaded.size > 20 * 1024 * 1024:
                st.error(f"{uploaded.name}: file exceeds 20 MB")
                continue

            if uploaded.name in document_names():
                st.info(f"{uploaded.name}: already indexed")
                continue

            pdf_path = upload_folder / uploaded.name
            pdf_path.write_bytes(uploaded.getvalue())
            pages = ingest_documents([pdf_path])
            if not pages:
                st.warning(f"{uploaded.name}: no readable text")
                continue

            chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
            embeddings = embed_texts([chunk["content"] for chunk in chunks], model)
            store.add(chunks, embeddings)
            st.session_state.pages.extend(pages)
            processed += 1

        if processed:
            st.success(f"Processed {processed} PDF(s)")
            st.rerun()


if page_name == "Overview":
    st.title("Document Intelligence Overview")

    average_latency = (
        sum(st.session_state.latencies) / len(st.session_state.latencies)
        if st.session_state.latencies else 0
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents", len(document_names()))
    col2.metric("Chunks", store.chunk_count)
    col3.metric("Queries", st.session_state.query_count)
    col4.metric("Average latency", f"{average_latency:.2f}s")

    st.subheader("Structured document summaries")
    if st.button("Extract summaries", disabled=not GEMINI_API_KEY):
        with st.spinner("Using Gemini to analyze documents..."):
            for name in document_names():
                pages = [
                    page for page in st.session_state.pages
                    if page["document_name"] == name
                ]
                try:
                    summary = extract_document_summary(name, pages, gemini)
                    st.session_state.summaries[name] = summary.model_dump()
                except Exception as exc:
                    st.error(f"{name}: {exc}")

    if st.session_state.summaries:
        summary_rows = []
        for name, summary in st.session_state.summaries.items():
            summary_rows.append({
                "Document": name,
                "Title": summary["title"],
                "Topics": ", ".join(summary["key_topics"]),
                "Action Items": ", ".join(summary["action_items"]),
                "Obligations": ", ".join(summary["obligations"]),
                "Risk": summary["risk_level"],
                "Risk Reason": summary["risk_reason"],
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Click Extract summaries to analyze the indexed documents.")

    if st.session_state.summaries:
        risks = pd.DataFrame([
            {"Risk": summary["risk_level"]}
            for summary in st.session_state.summaries.values()
        ])
        st.subheader("Risk distribution")
        st.bar_chart(risks["Risk"].value_counts())

    st.subheader("Document statistics")
    st.dataframe(pd.DataFrame(show_document_rows()), use_container_width=True, hide_index=True)

    st.subheader("Recent queries")
    if st.session_state.chat_history:
        st.dataframe(pd.DataFrame([
            {
                "Question": item["question"],
                "Refused": "Yes" if item["response"]["refusal_status"] else "No",
                "Latency": f"{item['response']['latency']:.2f}s",
            }
            for item in reversed(st.session_state.chat_history[-10:])
        ]), use_container_width=True, hide_index=True)
    else:
        st.caption("No questions asked yet.")


elif page_name == "RAG Chat":
    st.title("RAG Chat")
    st.caption("Answers are grounded in uploaded PDF documents.")

    if not st.session_state.chat_history:
        st.info("Example: What is the vendor payment deadline?")

    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["response"]["answer"])
            st.caption(f"Latency: {item['response']['latency']:.2f}s")

    question = st.text_input("Ask a question", placeholder="What are the termination conditions?")
    submit, clear = st.columns([1, 4])

    if submit.button("Submit", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Enter a question.")
        else:
            with st.spinner("Searching documents..."):
                response = rag.answer(question)

            st.session_state.chat_history.append({
                "question": question,
                "response": response,
            })
            st.session_state.query_count += 1
            st.session_state.latencies.append(response["latency"])

            st.markdown(f'<div class="answer">{response["answer"]}</div>', unsafe_allow_html=True)
            st.caption(f"Latency: {response['latency']:.2f}s")

            for source in response["retrieved_sources"]:
                citation = (
                    f"[Source: {source['document_name']}, Page: {source['page_number']}, "
                    f"Chunk: {source['chunk_id']}]"
                )
                with st.expander(
                    f"{source['document_name']} | Page {source['page_number']} "
                    f"| Score {source['score']:.3f}"
                ):
                    st.write(source["content"])
                    st.code(citation)

    if clear.button("Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.query_count = 0
        st.session_state.latencies = []
        st.rerun()


else:
    st.title("Mini RAG Evaluation")
    st.write("This runs five questions through the actual FAISS vector store.")

    for test in EVALUATION_TESTS:
        st.write(f"- **{test['question']}**")
        st.caption(f"Expected source: {test['expected_source']}")

    if st.button("Run Evaluation", type="primary"):
        with st.spinner("Testing retrieval..."):
            st.session_state.evaluation = run_evaluation(store, model)

    if st.session_state.evaluation:
        result = st.session_state.evaluation
        st.metric("Retrieval Accuracy", f"{result['accuracy']:.1f}%")

        rows = [{
            "Question": row["question"],
            "Expected": row["expected_source"],
            "Actual": ", ".join(row["actual_sources"]),
            "Chunk IDs": ", ".join(row["chunk_ids"]),
            "Status": row["status"],
        } for row in result["results"]]

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
