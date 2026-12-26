# AI Document Assistant

A simple Streamlit app that lets you upload PDF, DOCX, TXT and Markdown files, search them with semantic + keyword (hybrid) retrieval, and ask questions using Groq.

## Features

- Local upload: PDF, DOCX, TXT and MD.
- PDF page numbers are preserved. DOCX/TXT/MD have no page number, so the page field is shown as `N/A`.
- Extracted text previews and document/chunk counts.
- Overlapping text chunking.
- Sentence Transformers embeddings using `all-MiniLM-L6-v2`.
- FAISS cosine-similarity search (embeddings are normalized).
- Keyword matching combined with semantic search.
- Groq answers grounded only in retrieved document chunks.
- Retrieved filename, page number, chunk text and scores shown below each answer.
- Optional Google Drive file/folder loading.
- Embeddings and the FAISS index are kept in Streamlit session state and are not recreated for each question.

## 1. Project files

```text
ai_document_assistant/
â”œâ”€â”€ app.py
â”œâ”€â”€ requirements.txt
â””â”€â”€ readme.md
```

## 2. Install locally

Use Python 3.11 (recommended). The requirements file uses compatible version ranges rather than overly strict pins.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```powershell
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 3. Configure Groq

Create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

The key is read from Streamlit secrets. It is not stored in `app.py`.

The app currently uses Groq model `openai/gpt-oss-120b`. Groq's model deprecation notes list this as the recommended replacement for the retired `llama-3.3-70b-versatile` model. Check the current model list in your Groq Console if model availability changes.

## 4. Run

```bash
streamlit run app.py
```

## 5. Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `readme.md` to GitHub.
2. Create a Streamlit Community Cloud app and select `app.py` as the entry point.
3. In **App settings â†’ Secrets**, add:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

4. Deploy the app.

Do not commit `.streamlit/secrets.toml` or any API key to GitHub. Add `.streamlit/secrets.toml` to `.gitignore` if you use local secrets.

## 6. Optional Google Drive setup

The app uses the Google Drive API in read-only mode. Configure one of these options in Streamlit secrets:

### Option A: Service account (simple for a controlled folder)

1. Create a Google Cloud project and enable the Google Drive API.
2. Create a service account and download its JSON key.
3. Share the Drive files/folder with the service-account email address.
4. Add the full JSON content to Streamlit secrets:

```toml
GOOGLE_SERVICE_ACCOUNT_JSON = 
