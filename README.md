# Document Q&A API (RAG + FastAPI + ChromaDB)

A REST API that lets you upload documents and ask questions about them,
with answers grounded in the document content and cited by source chunk.

## Architecture

```
 Upload             Ask
   │                 │
   ▼                 ▼
┌─────────┐    ┌──────────────┐
│ Extract │    │ Embed question│
│  text   │    └──────┬───────┘
└────┬────┘           │
     ▼                ▼
┌─────────┐    ┌──────────────┐
│  Chunk  │    │ Vector search│
│  text   │    │  (ChromaDB)  │
└────┬────┘    └──────┬───────┘
     ▼                ▼
┌─────────┐    ┌──────────────┐
│  Embed  │    │  Build prompt │
│ + store │    │ with retrieved│
│ (Chroma)│    │    context    │
└─────────┘    └──────┬───────┘
                       ▼
                ┌──────────────┐
                │ Ollama (LLM) │
                │  generates   │
                │ cited answer │
                └──────────────┘
```

## Setup

1. **Install Ollama** (local LLM runtime): https://ollama.com
   ```bash
   ollama pull llama3.2
   ollama serve
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the API:**
   ```bash
   uvicorn main:app --reload
   ```
   First request will download a small embedding model (~90MB, one-time).

4. **Try it:**
   ```bash
   # Upload a document
   curl -X POST http://localhost:8000/upload \
     -F "file=@sample.txt"

   # Ask a question
   curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What is ChromaDB used for?"}'
   ```

   Or use the interactive docs at http://localhost:8000/docs

## Run with Docker

```bash
docker build -t doc-qa-api .
docker run -p 8000:8000 doc-qa-api
```

Note: when running Ollama on the host machine and the API in Docker, point
`OLLAMA_URL` to `http://host.docker.internal:11434/api/generate`.

## Design notes

- **Chunking:** simple fixed-size character chunking with overlap. Good
  enough for a v1 — a natural next improvement is sentence-aware or
  semantic chunking.
- **Embeddings:** uses ChromaDB's bundled `all-MiniLM-L6-v2` model, so no
  API key or external embedding service is needed.
- **Generation:** calls a locally running Ollama model, so the whole
  pipeline runs with no paid API keys — useful for a portfolio project.
- **Multi-document support:** each upload gets a `doc_id`; pass it to
  `/ask` to restrict retrieval to one document, or omit it to search
  across everything you've uploaded.

## Possible extensions (good talking points in an interview)

- Swap Ollama for a hosted LLM API behind an env var toggle
- Add a `/documents` endpoint to list/delete uploaded docs
- Add authentication (API key middleware)
- Add streaming responses (`StreamingResponse` in FastAPI)
- Swap fixed-size chunking for recursive/semantic chunking
- Add a simple Streamlit or React frontend
