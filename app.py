from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import GROK_API_KEY, GROK_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
from src.chunking import chunk_pages
from src.document_extraction import extract_document_summary
from src.embeddings import embed_texts, load_embedding_model
from src.evaluation import EVALUATION_TESTS, run_evaluation
from src.groq_client import GroqClient
from src.ingestion import ingest_documents
from src.rag_pipeline import RAGPipeline
from src.vector_store import FaissVectorStore


st.set_page_config(
    page_title="DocIntel | Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
.stApp { background: #f4f6fb; color: #14213d; }
.block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stHeader"] { background: rgba(244, 246, 251, .85); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #10172a 0%, #172642 100%); }
[data-testid="stSidebar"] * { color: #e6edf7; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.06); border: 1px dashed rgba(255,255,255,.35);
}
[data-testid="stMetric"] {
    background: #fff; border: 1px solid #e6eaf2; border-radius: 16px;
    padding: 18px 20px; box-shadow: 0 6px 20px rgba(22, 34, 58, .04);
}
[data-testid="stMetricLabel"] { color: #667085; font-weight: 600; }
[data-testid="stMetricValue"] { color: #14213d; }
.hero-card {
    background: radial-gradient(circle at 90% 15%, rgba(108, 139, 255, .42), transparent 28%),
                linear-gradient(120deg, #121d38 0%, #1c3b66 58%, #315e8b 100%);
    color: #fff; border-radius: 24px; padding: 34px 38px; margin: 0 0 24px;
    box-shadow: 0 18px 40px rgba(27, 55, 96, .18);
}
.hero-eyebrow { color: #b8d5ff; font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }
.hero-title { color: #fff; font-size: clamp(2rem, 4vw, 3.2rem); font-weight: 750; line-height: 1.08; margin: 12px 0; letter-spacing: -.04em; }
.hero-copy { color: #d7e5f7; font-size: 1.04rem; max-width: 720px; margin: 0; }
.section-label { color: #667085; font-size: .78rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
.empty-card {
    background: #fff; border: 1px solid #e6eaf2; border-radius: 18px;
    padding: 24px; color: #475467;
}
[data-testid="stChatMessage"] {
    background: #fff; border: 1px solid #e6eaf2; border-radius: 16px;
    padding: 16px 20px; box-shadow: 0 4px 14px rgba(22, 34, 58, .035);
}
[data-testid="stExpander"] { border-color: #e6eaf2; border-radius: 12px; }
div.stButton > button { border-radius: 10px; font-weight: 600; }
div.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #3858d6, #5948c7); border: 0;
}
h1, h2, h3 { letter-spacing: -.025em; color: #14213d; }
</style>
""", unsafe_allow_html=True)


def initialize_state():
    st.session_state.setdefault("active_page", "Overview")
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("query_count", 0)
    st.session_state.setdefault("latencies", [])
    st.session_state.setdefault("pages", [])
    st.session_state.setdefault("summaries", {})
    st.session_state.setdefault("evaluation", None)


def set_active_page(page_name):
    st.session_state.active_page = page_name


def queue_question(question):
    st.session_state.pending_question = question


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
groq = GroqClient()
rag = RAGPipeline(store, model, groq)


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


def render_sources(sources):
    if not sources:
        return
    source_labels = " · ".join(
        f"{source['document_name']} · p. {source['page_number']}"
        for source in sources
    )
    st.caption(f"Sources: {source_labels}")
    with st.expander(f"Source details ({len(sources)})"):
        for source in sources:
            st.markdown(
                f"**{source['document_name']}** · Page {source['page_number']} "
                f"· Match {source['score']:.3f}"
            )
            st.write(source["content"])
            st.caption(f"Chunk {source['chunk_id']}")


with st.sidebar:
    st.markdown("## ◈ DocIntel")
    st.caption("DOCUMENT INTELLIGENCE WORKSPACE")
    st.divider()

    page_name = st.radio(
        "Workspace",
        ["Overview", "Ask documents", "Document library", "Evaluation"],
        label_visibility="collapsed",
        key="active_page",
    )

    st.divider()
    st.caption("KNOWLEDGE BASE")
    st.write(f"**{len(document_names())}** documents · **{store.chunk_count}** chunks")

    if GROK_API_KEY:
        st.success("Groq connection configured")
    else:
        st.error("Groq API key missing")
        st.caption("Add GROK_API_KEY to .env or Streamlit Secrets.")
    st.caption(f"ACTIVE MODEL · {GROK_MODEL}")

    st.divider()
    st.caption("ADD TO KNOWLEDGE BASE")
    uploaded_files = st.file_uploader(
        "Drop PDFs here or browse",
        type=["pdf"],
        accept_multiple_files=True,
        help="PDF files up to 20 MB each.",
    )

    if st.button(
        "＋  Process documents",
        type="primary",
        width="stretch",
        disabled=not uploaded_files,
    ):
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
            st.success(f"Added {processed} PDF(s) to your knowledge base.")
            st.rerun()


if page_name == "Overview":
    st.markdown("""
    <div class="hero-card">
      <div class="hero-eyebrow">YOUR DOCUMENTS, IN CONTEXT</div>
      <div class="hero-title">Clarity across every document.</div>
      <p class="hero-copy">Ask questions in natural language, get answers grounded in your PDFs,
      and trace every response back to its source.</p>
    </div>
    """, unsafe_allow_html=True)

    average_latency = (
        sum(st.session_state.latencies) / len(st.session_state.latencies)
        if st.session_state.latencies else 0
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents indexed", len(document_names()))
    col2.metric("Searchable passages", store.chunk_count)
    col3.metric("Questions answered", st.session_state.query_count)
    col4.metric("Average response", f"{average_latency:.2f}s")

    left, right = st.columns([1.45, 1])
    with left:
        st.markdown('<p class="section-label">KNOWLEDGE BASE</p>', unsafe_allow_html=True)
        st.subheader("Your indexed documents")
        rows = show_document_rows()
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.markdown(
                '<div class="empty-card"><strong>Your library is ready.</strong><br>'
                'Upload a PDF from the sidebar to start building your searchable knowledge base.</div>',
                unsafe_allow_html=True,
            )
    with right:
        st.markdown('<p class="section-label">GET STARTED</p>', unsafe_allow_html=True)
        st.subheader("What would you like to do?")
        with st.container(border=True):
            st.write("**Ask your documents**")
            st.caption("Get a grounded answer with page-level source references.")
            st.button(
                "Open document chat  →",
                type="primary",
                width="stretch",
                on_click=set_active_page,
                args=("Ask documents",),
            )
        with st.container(border=True):
            st.write("**Explore your library**")
            st.caption("Review indexed PDFs and generate structured summaries.")
            st.button(
                "View document library  →",
                width="stretch",
                on_click=set_active_page,
                args=("Document library",),
            )

    st.markdown('<p class="section-label">RECENT ACTIVITY</p>', unsafe_allow_html=True)
    st.subheader("Recent questions")
    if st.session_state.chat_history:
        recent_questions = pd.DataFrame([
            {
                "Question": item["question"],
                "Sources": len(item["response"]["retrieved_sources"]),
                "Response time": f"{item['response']['latency']:.2f}s",
            }
            for item in reversed(st.session_state.chat_history[-5:])
        ])
        st.dataframe(recent_questions, width="stretch", hide_index=True)
    else:
        st.caption("Your recent questions will appear here.")


elif page_name == "Ask documents":
    st.markdown('<p class="section-label">GROUNDED DOCUMENT SEARCH</p>', unsafe_allow_html=True)
    st.title("Ask your documents")
    st.caption("Answers are generated only from your indexed PDFs and include source references.")

    if not st.session_state.chat_history:
        st.markdown('<div class="empty-card"><strong>Start with a question</strong><br>'
                    'Choose a suggestion or ask something specific about your documents.</div>',
                    unsafe_allow_html=True)
        suggestions = [
            "What is the vendor payment deadline?",
            "What are the termination conditions?",
            "What is the service response time?",
        ]
        suggestion_cols = st.columns(len(suggestions))
        for index, suggestion in enumerate(suggestions):
            suggestion_cols[index].button(
                suggestion,
                key=f"question_suggestion_{index}",
                width="stretch",
                on_click=queue_question,
                args=(suggestion,),
            )

    toolbar_col, _ = st.columns([1, 5])
    with toolbar_col:
        if st.button("Clear conversation", disabled=not st.session_state.chat_history):
            st.session_state.chat_history = []
            st.session_state.query_count = 0
            st.session_state.latencies = []
            st.rerun()

    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.markdown("**Answer**")
            st.markdown(item["response"]["answer"])
            st.caption(f"Latency: {item['response']['latency']:.2f}s")
            render_sources(item["response"]["retrieved_sources"])

    question = st.chat_input("Ask a question about your documents...")
    if question is None:
        question = st.session_state.pop("pending_question", None)
    if question:
        with st.spinner("Searching your documents and preparing an answer..."):
            response = rag.answer(question)
        st.session_state.chat_history.append({
            "question": question,
            "response": response,
        })
        st.session_state.query_count += 1
        st.session_state.latencies.append(response["latency"])
        st.rerun()


elif page_name == "Document library":
    st.markdown('<p class="section-label">KNOWLEDGE BASE</p>', unsafe_allow_html=True)
    st.title("Document library")
    st.caption("Review indexed files, inspect coverage, and create structured summaries.")

    document_rows = show_document_rows()
    col1, col2, col3 = st.columns(3)
    col1.metric("Indexed documents", len(document_names()))
    col2.metric("Pages processed", len(st.session_state.pages))
    col3.metric("Searchable passages", store.chunk_count)

    st.subheader("Indexed files")
    if document_rows:
        st.dataframe(pd.DataFrame(document_rows), width="stretch", hide_index=True)
    else:
        st.info("No documents have been indexed yet. Add PDFs using the sidebar.")

    st.divider()
    summary_col, help_col = st.columns([1, 2])
    with summary_col:
        extract_summaries = st.button(
            "Generate document summaries",
            type="primary",
            disabled=not GROK_API_KEY or not document_names(),
            width="stretch",
        )
    with help_col:
        st.caption("Summaries identify key topics, action items, obligations, and potential risk.")

    if extract_summaries:
        progress = st.progress(0, text="Preparing document summaries...")
        names = document_names()
        for index, name in enumerate(names, start=1):
            pages = [
                page for page in st.session_state.pages
                if page["document_name"] == name
            ]
            try:
                with st.spinner(f"Analyzing {name}..."):
                    summary = extract_document_summary(name, pages, groq)
                st.session_state.summaries[name] = summary.model_dump()
            except Exception as exc:
                st.error(f"{name}: {exc}")
            progress.progress(index / len(names), text=f"Processed {index} of {len(names)} documents")
        progress.empty()

    if st.session_state.summaries:
        st.subheader("Structured insights")
        for name, summary in st.session_state.summaries.items():
            with st.expander(f"{summary['title']} · {name}", expanded=False):
                summary_col, risk_col = st.columns([3, 1])
                with summary_col:
                    st.markdown("**Key topics**")
                    st.write(", ".join(summary["key_topics"]) or "None identified")
                    st.markdown("**Action items**")
                    st.write(", ".join(summary["action_items"]) or "None identified")
                    st.markdown("**Obligations**")
                    st.write(", ".join(summary["obligations"]) or "None identified")
                with risk_col:
                    st.metric("Risk level", summary["risk_level"])
                st.markdown("**Risk context**")
                st.write(summary["risk_reason"])


else:
    st.markdown('<p class="section-label">RETRIEVAL QUALITY</p>', unsafe_allow_html=True)
    st.title("Evaluation")
    st.caption("Check whether the knowledge base retrieves the expected document for each sample question.")

    for test in EVALUATION_TESTS:
        with st.container(border=True):
            st.write(f"**{test['question']}**")
            st.caption(f"Expected source · {test['expected_source']}")

    if st.button("Run retrieval evaluation", type="primary"):
        with st.spinner("Evaluating retrieval against the indexed documents..."):
            st.session_state.evaluation = run_evaluation(store, model)

    if st.session_state.evaluation:
        result = st.session_state.evaluation
        passed = sum(row["status"] == "PASS" for row in result["results"])
        metric_col, detail_col = st.columns([1, 3])
        metric_col.metric("Retrieval accuracy", f"{result['accuracy']:.1f}%")
        detail_col.metric("Expected documents retrieved", f"{passed} / {len(result['results'])}")

        rows = [{
            "Question": row["question"],
            "Expected": row["expected_source"],
            "Actual": ", ".join(row["actual_sources"]),
            "Chunk IDs": ", ".join(row["chunk_ids"]),
            "Status": row["status"],
        } for row in result["results"]]

        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
