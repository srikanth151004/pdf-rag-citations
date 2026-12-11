# PDF Q&A with LangChain, FAISS, and Page Citations

A Streamlit application that lets users upload a PDF, split its text into overlapping chunks, generate vector embeddings stored in **FAISS**, and ask questions answered with **page-level citations** and expandable source excerpts.

## Features

- **PDF Upload & Text Extraction**: Uses `PyPDFLoader` (`pypdf`) to extract text page by page while preserving 1-based page numbers and source filenames. Handles empty or image-only/scanned PDFs with clear error messages.
- **Configurable Text Chunking**: Splits document pages using `RecursiveCharacterTextSplitter` with customizable `chunk_size` and `chunk_overlap` while retaining page metadata and character offsets.
- **FAISS Vector Indexing**: Generates embeddings with `OpenAIEmbeddings` (or any OpenAI-compatible endpoint) and indexes chunks in an in-memory `FAISS` vector store, cached in Streamlit session state by file hash.
- **Grounded Answers with Page Citations**: Retrieves the top-k most relevant chunks via similarity search, formats them with `[Excerpt N | Page X]` labels, prompts the chat model to cite pages inline as `[Page X]`, and displays cited page summaries alongside expandable source excerpts with L2 distance scores.

## Project Structure

```text
pdf-rag-app/
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions CI running unit tests
├── app.py                     # Streamlit UI and chat session workflow
├── rag_pipeline.py            # PDF loading, chunking, FAISS indexing, and cited Q&A logic
├── requirements.txt           # Python dependencies
├── .env.example               # Example environment variable configuration
├── .gitignore
├── LICENSE                    # MIT License
├── README.md
└── tests/
    └── test_rag_pipeline.py   # Offline unit tests for the RAG pipeline
```

## Setup

### 1. Create and activate a virtual environment

On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your API key

You can either enter your OpenAI API key directly in the app sidebar, or copy `.env.example` to `.env` and set it there:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
OPENAI_API_KEY=sk-...
```

> **Optional OpenAI-compatible providers:** You can set `OPENAI_BASE_URL` in `.env` or under **Advanced Settings → Custom Base URL** in the sidebar to point to compatible endpoints (such as Ollama, LM Studio, or OpenRouter).

## Running the App

```bash
streamlit run app.py
```

Then:
1. Enter your API key in the sidebar (if not loaded from `.env`).
2. Upload a text-based PDF file.
3. Ask questions in the chat box at the bottom.
4. Expand **View Source Excerpts** under any answer to inspect the exact retrieved PDF chunks and page numbers.

## Running Tests

The unit tests use deterministic mock embeddings and a fake runnable LLM so they run offline without an API key:

```bash
python -m unittest discover -s tests
```

## Configuration Options (Sidebar → Advanced Settings)

- **Chat Model**: Default `gpt-4o-mini`
- **Embedding Model**: Default `text-embedding-3-small`
- **Chunk Size**: `200`–`4000` characters (default `1000`)
- **Chunk Overlap**: `0`–`1000` characters (default `200`)
- **Retrieved Chunks (Top-K)**: `1`–`10` chunks (default `4`)
- **Custom Base URL**: Optional endpoint override for OpenAI-compatible APIs

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
