import os
import faiss
import json
import logging
import numpy as np
import requests
import nltk
from fastapi import FastAPI, UploadFile, File, HTTPException
from PyPDF2 import PdfReader
from docx import Document
from nltk.tokenize import sent_tokenize
from typing import List

# ------------------------------
# Setup
# ------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="Local Ollama RAG API", version="1.0")

DOCS_FOLDER = "docs"
INDEX_FOLDER = "faiss_index"
INDEX_FILE = os.path.join(INDEX_FOLDER, "index.faiss")
CHUNK_SIZE = 500
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3"

os.makedirs(DOCS_FOLDER, exist_ok=True)
os.makedirs(INDEX_FOLDER, exist_ok=True)

# nltk downloads
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# ------------------------------
# Global variables
# ------------------------------
index = None
documents = []  # list of text chunks


# ------------------------------
# Helper functions
# ------------------------------
def get_embedding(text: str) -> list:
    if not text.strip():
        return []
    try:
        response = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=30
        )
        response.raise_for_status()
        data = response.json()
        emb = data.get("embedding") or data.get("data", {}).get("embedding", [])
        return emb
    except Exception as e:
        logging.error(f"Embedding failed: {e}")
        return []


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> List[str]:
    sentences = sent_tokenize(text)
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) < chunk_size:
            current += " " + sent
        else:
            chunks.append(current.strip())
            current = sent
    if current:
        chunks.append(current.strip())
    return [c for c in chunks if c.strip()]


def extract_text_from_pdf(path: str) -> str:
    text = ""
    with open(path, "rb") as f:
        pdf = PdfReader(f)
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


def extract_text_from_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join([p.text for p in doc.paragraphs])


def extract_text_from_file(path: str) -> str:
    if path.endswith(".pdf"):
        return extract_text_from_pdf(path)
    elif path.endswith(".docx"):
        return extract_text_from_docx(path)
    elif path.endswith(".txt"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        logging.warning(f"Unsupported file type: {path}")
        return ""


def build_index_from_folder():
    global documents, index
    documents = []
    files = [f for f in os.listdir(DOCS_FOLDER) if f.endswith((".pdf", ".docx", ".txt"))]
    if not files:
        logging.warning("No valid documents in docs/")
        return None

    all_chunks = []
    for f in files:
        text = extract_text_from_file(os.path.join(DOCS_FOLDER, f))
        chunks = chunk_text(text)
        all_chunks.extend(chunks)

    if not all_chunks:
        logging.warning("No valid text chunks found.")
        return None

    logging.info(f"Creating embeddings for {len(all_chunks)} chunks...")
    embeddings = []
    valid_chunks = []

    for i, chunk in enumerate(all_chunks):
        emb = get_embedding(chunk)
        if emb:
            embeddings.append(emb)
            valid_chunks.append(chunk)
        else:
            logging.warning(f"Chunk {i} produced empty embedding, skipped.")

    if not embeddings:
        logging.error("No valid embeddings produced.")
        return None

    vecs = np.array(embeddings, dtype="float32")
    dim = vecs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vecs)
    faiss.write_index(index, INDEX_FILE)

    documents = valid_chunks
    logging.info(f"FAISS index saved with {index.ntotal} vectors.")
    return index


def load_index():
    global index, documents
    if os.path.exists(INDEX_FILE):
        index = faiss.read_index(INDEX_FILE)
        logging.info("Loaded existing FAISS index.")
        # documents must be rebuilt from files (chunks are in same order)
        documents = []
        files = [f for f in os.listdir(DOCS_FOLDER) if f.endswith((".pdf", ".docx", ".txt"))]
        for f in files:
            text = extract_text_from_file(os.path.join(DOCS_FOLDER, f))
            documents.extend(chunk_text(text))
    else:
        logging.info("No existing index found. Rebuilding...")
        build_index_from_folder()


def query_llm(context: str, question: str) -> str:
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer clearly and concisely:"
    try:
        response = requests.post(
            "http://localhost:11434/api/completions",
            json={"model": LLM_MODEL, "prompt": prompt, "max_tokens": 300, "temperature": 0.0},
            timeout=120
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()
    except Exception as e:
        logging.error(f"LLM generation failed: {e}")
        return "Error generating response from LLM."


# ------------------------------
# FastAPI events
# ------------------------------
@app.on_event("startup")
def startup_event():
    load_index()


# ------------------------------
# API Endpoints
# ------------------------------
@app.post("/ingest")
async def ingest_file(file: UploadFile = File(...)):
    save_path = os.path.join(DOCS_FOLDER, file.filename)
    with open(save_path, "wb") as f:
        f.write(await file.read())

    text = extract_text_from_file(save_path)
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No valid text extracted.")

    embeddings = []
    valid_chunks = []

    for i, chunk in enumerate(chunks):
        emb = get_embedding(chunk)
        if emb:
            embeddings.append(emb)
            valid_chunks.append(chunk)
        else:
            logging.warning(f"Chunk {i} produced empty embedding, skipped.")

    if not embeddings:
        return {"status": "error", "detail": "No valid embeddings generated."}

    global index, documents
    vecs = np.array(embeddings, dtype="float32")
    if index is None:
        index = faiss.IndexFlatL2(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, INDEX_FILE)
    documents.extend(valid_chunks)

    return {"status": "success", "vectors_added": len(valid_chunks)}


@app.post("/query")
async def query_rag(payload: dict):
    question = payload.get("question")
    if not question:
        raise HTTPException(status_code=400, detail="Missing 'question' field")

    global index, documents
    if index is None or len(documents) == 0:
        raise HTTPException(status_code=503, detail="No index available")

    q_emb = np.array([get_embedding(question)], dtype="float32")
    if q_emb.shape[1] != index.d:
        raise HTTPException(status_code=400, detail="Query embedding dimension mismatch")

    D, I = index.search(q_emb, k=min(3, len(documents)))
    retrieved = [documents[i] for i in I[0] if 0 <= i < len(documents)]
    context = "\n".join(retrieved)
    answer = query_llm(context, question)

    return {"answer": answer, "context_used": retrieved, "distances": D.tolist()}


@app.post("/rebuild_index")
def rebuild_index():
    global index
    idx = build_index_from_folder()
    if idx is None:
        raise HTTPException(status_code=500, detail="Failed to rebuild index.")
    return {"status": "success", "vectors_indexed": index.ntotal}


# ------------------------------
# Run
# ------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
