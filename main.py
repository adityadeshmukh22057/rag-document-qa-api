"""
Document Q&A API — RAG over uploaded documents using FastAPI + ChromaDB.

Flow:
  1. POST /upload   -> upload a PDF or .txt file. It gets chunked, embedded,
                        and stored in a local Chroma vector store.
  2. POST /ask      -> ask a question. Relevant chunks are retrieved from
                        Chroma and passed to a local LLM (via Ollama) to
                        generate a grounded, cited answer.
  3. GET  /health   -> basic health check.

Run locally:
  uvicorn main:app --reload

Requires Ollama running locally (https://ollama.com) with a model pulled, e.g.:
  ollama pull llama3.2
"""

import os
import uuid
import re
from typing import List

import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import chromadb
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_store")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 50        # characters of overlap between chunks
TOP_K = 4                 # number of chunks to retrieve per question

# ---------------------------------------------------------------------------
# App + vector store setup
# ---------------------------------------------------------------------------
app = FastAPI(title="Document Q&A API", version="1.0.0")

# Chroma's default embedding function (all-MiniLM-L6-v2) is used automatically
# when we don't pass a custom one. It downloads once on first use.
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = chroma_client.get_or_create_collection(name="documents")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str
    doc_id: str | None = None   # optional: restrict search to one uploaded doc


class AskResponse(BaseModel):
    answer: str
    sources: List[dict]


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_indexed: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract raw text from an uploaded PDF or plain text file."""
    if filename.lower().endswith(".pdf"):
        import io
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file_bytes.decode("utf-8", errors="ignore")


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks on sentence boundaries where possible."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
    return [c for c in chunks if c]


async def generate_with_ollama(prompt: str) -> str:
    """Call a locally running Ollama model to generate an answer."""
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                OLLAMA_URL,
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Could not reach Ollama. Is it running? (`ollama serve`)",
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "documents_indexed": collection.count()}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")

    file_bytes = await file.read()
    text = extract_text(file_bytes, file.filename)
    chunks = chunk_text(text)

    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in file.")

    doc_id = str(uuid.uuid4())[:8]
    ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id, "filename": file.filename, "chunk_index": i} for i in range(len(chunks))]

    collection.add(documents=chunks, ids=ids, metadatas=metadatas)

    return UploadResponse(doc_id=doc_id, filename=file.filename, chunks_indexed=len(chunks))


@app.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    where_filter = {"doc_id": req.doc_id} if req.doc_id else None
    results = collection.query(
        query_texts=[req.question],
        n_results=TOP_K,
        where=where_filter,
    )

    retrieved_docs = results.get("documents", [[]])[0]
    retrieved_meta = results.get("metadatas", [[]])[0]

    if not retrieved_docs:
        raise HTTPException(status_code=404, detail="No relevant content found. Upload a document first.")

    context = "\n\n".join(f"[Source {i+1}]: {chunk}" for i, chunk in enumerate(retrieved_docs))

    prompt = f"""Answer the question using ONLY the context below. Cite sources like [Source 1].
If the answer isn't in the context, say so honestly.

Context:
{context}

Question: {req.question}

Answer:"""

    answer = await generate_with_ollama(prompt)

    sources = [
        {"source_label": f"Source {i+1}", "filename": meta["filename"], "chunk_index": meta["chunk_index"], "text_preview": retrieved_docs[i][:150]}
        for i, meta in enumerate(retrieved_meta)
    ]

    return AskResponse(answer=answer, sources=sources)
