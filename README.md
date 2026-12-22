# Enterprise Document Intelligence Dashboard

A simple Streamlit application that reads PDFs, searches their text, and answers questions using Groq-hosted models.

## Features

- Upload PDFs or use the three bundled sample PDFs
- Search PDF content with local embeddings and FAISS
- Answer questions with Groq
- Show page and chunk citations
- Extract structured document summaries
- Run five retrieval tests

## Architecture

```mermaid
flowchart LR
    PDF[Uploaded or sample PDFs] --> ING[PyMuPDF ingestion]
    ING --> CHUNK[Text chunking]
    CHUNK --> EMB[all-MiniLM-L6-v2]
    EMB --> FAISS[FAISS IndexFlatIP]
    QUESTION[User question] --> EMBQ[Question embedding]
    EMBQ --> FAISS
    FAISS --> CONTEXT[Top relevant chunks]
    CONTEXT --> GROQ[Groq API]
    GROQ --> ANSWER[Grounded answer + citations]
```

## Technology Stack

- Python 3.11+
- Streamlit
- OpenAI Python SDK, configured for Groq's API
- Sentence Transformers
- FAISS CPU
- PyMuPDF
- Pydantic
- Pandas

## Project Structure

```text
enterprise-document-intelligence/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── config/
├── src/
├── data/sample_documents/
├── tests/
└── .streamlit/config.toml
```

## Installation

```powershell
cd enterprise-document-intelligence
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Groq Configuration

Copy `.env.example` to `.env` and set a valid key:

```text
GROK_API_KEY=your_groq_api_key_here
GROK_MODEL=openai/gpt-oss-120b
```

`GROK_MODEL` is set to `openai/gpt-oss-120b`, a model ID used by Groq. The application sends chat-completion requests to `https://api.groq.com/openai/v1`.

The key is read from `GROK_API_KEY` or Streamlit Secrets. It is never written to chat responses or logs.

For Streamlit Community Cloud, add:

```toml
GROK_API_KEY = "..."
GROK_MODEL = "openai/gpt-oss-120b"
```

under **Advanced settings → Secrets**.

## Local Execution

```powershell
streamlit run app.py
```

Open the URL printed in the terminal, normally `http://localhost:8501`.

## Sample Questions

- What is the vendor payment deadline?
- What are the termination conditions?
- What is the service response time?
- Under what conditions can customers request refunds?
- How long does a refund take to process?
- What maintenance responsibilities does the service provider have?

## RAG Pipeline

1. PyMuPDF extracts text with filename and page metadata.
2. Text is split into overlapping chunks.
3. Chunks and questions use normalized local `all-MiniLM-L6-v2` embeddings.
4. FAISS `IndexFlatIP` retrieves the top four chunks.
5. Results below the cosine relevance threshold are treated as insufficient context.
6. Groq receives only the retrieved context and must cite retrieved sources.
7. Unsupported questions are refused.

## Structured Extraction

The Groq response is parsed as JSON and validated with Pydantic `DocumentSummary`. Long documents are processed in sections, with topics, actions, obligations, and risk fields combined into one final summary.

## Evaluation

The mini evaluation sends five predefined questions through the actual FAISS retrieval implementation. It checks whether the expected PDF appears among the top three retrieved sources.

`Retrieval Accuracy = PASS count / 5 × 100`

## Testing

```powershell
pytest -q
```

Tests cover extraction, empty PDFs, chunk metadata, Pydantic validation, and vector retrieval. They do not require a paid Groq call.

## Deployment to Streamlit Community Cloud

1. Push this project to a public or private GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io/) and choose **New app**.
3. Select the repository and set the main file to `enterprise-document-intelligence/app.py`.
4. Set Python to 3.11.
5. Add `GROK_API_KEY` and `GROK_MODEL` in Secrets.
6. Deploy.

The bundled PDFs allow the index to rebuild after each restart.

## Security

- Never commit `.env` or `.streamlit/secrets.toml`.
- API keys are excluded by `.gitignore`.
- Uploaded files are restricted to PDF and a 20 MB size limit.
- Groq initialization and API errors are reported without exposing credentials.

## Example Screenshots

Screenshots may be added here after running the application locally or deploying to Streamlit Community Cloud.
