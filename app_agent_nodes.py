import os
import faiss
import json
import logging
import numpy as np
import subprocess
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

app = FastAPI(title="Agentic RAG API", version="1.0")

DOCS_FOLDER = "docs"
INDEX_FOLDER = "faiss_index"
INDEX_FILE = os.path.join(INDEX_FOLDER, "index.faiss")
CHUNK_SIZE = 500
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"

os.makedirs(DOCS_FOLDER, exist_ok=True)
os.makedirs(INDEX_FOLDER, exist_ok=True)

# NLTK downloads
for pkg in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# ------------------------------
# Helper Functions
# ------------------------------
def get_embedding(text: str) -> list:
    """Get embedding from Ollama CLI"""
    if not text.strip():
        return []
    try:
        result = subprocess.run(
            ["ollama", "embed", EMBED_MODEL, text, "--json"],
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode != 0:
            logging.error(f"Ollama embedding CLI error: {result.stderr}")
            return []
        data = json.loads(result.stdout)
        return data.get("embedding", [])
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

def query_llm(context: str, question: str) -> str:
    """Call Ollama CLI for LLM completion"""
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer clearly and concisely:"
    try:
        result = subprocess.run(
            ["ollama", "generate", LLM_MODEL, "--json", prompt],
            capture_output=True,
            text=True,
            timeout=120
        )
        if result.returncode != 0:
            logging.error(f"Ollama CLI error: {result.stderr}")
            return "Error generating response from LLM."
        data = json.loads(result.stdout)
        return data.get("completion", "").strip()
    except Exception as e:
        logging.error(f"LLM generation failed: {e}")
        return "Error generating response from LLM."

# ------------------------------
# Agentic Node Classes
# ------------------------------
class IngestNode:
    def process(self, file_path: str):
        text = extract_text_from_file(file_path)
        chunks = chunk_text(text)
        embeddings = [get_embedding(c) for c in chunks if get_embedding(c)]
        return {"chunks": chunks, "embeddings": embeddings}

class VectorStoreNode:
    def __init__(self):
        self.index = None
        self.documents = []

    def build_index(self, chunks: List[str], embeddings: List[List[float]]):
        if not embeddings:
            logging.warning("No valid embeddings to index")
            return
        vecs = np.array(embeddings, dtype="float32")
        dim = vecs.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(vecs)
        self.documents.extend(chunks)
        faiss.write_index(self.index, INDEX_FILE)
        logging.info(f"FAISS index saved with {self.index.ntotal} vectors.")

    def query(self, q_emb: List[float], top_k=3):
        if not self.index or not self.documents:
            return []
        D, I = self.index.search(np.array([q_emb], dtype="float32"), top_k)
        return [self.documents[i] for i in I[0] if 0 <= i < len(self.documents)]

class OllamaLLMNode:
    def process(self, context: str, question: str):
        return query_llm(context, question)

# ------------------------------
# RAG Agent
# ------------------------------
class RAGAgent:
    def __init__(self):
        self.ingest_node = IngestNode()
        self.vector_node = VectorStoreNode()
        self.llm_node = OllamaLLMNode()

    def ingest_file(self, file_path: str):
        out = self.ingest_node.process(file_path)
        self.vector_node.build_index(out["chunks"], out["embeddings"])

    def query(self, question: str):
        q_emb = get_embedding(question)
        chunks = self.vector_node.query(q_emb)
        context = "\n".join(chunks)
        return self.llm_node.process(context, question)

# ------------------------------
# Initialize Agent
# ------------------------------
agent = RAGAgent()

# Load existing FAISS index if present
if os.path.exists(INDEX_FILE):
    agent.vector_node.index = faiss.read_index(INDEX_FILE)
    for f in os.listdir(DOCS_FOLDER):
        path = os.path.join(DOCS_FOLDER, f)
        text = extract_text_from_file(path)
        agent.vector_node.documents.extend(chunk_text(text))
    logging.info("Loaded FAISS index and documents from DOCS_FOLDER.")

# ------------------------------
# FastAPI Endpoints
# ------------------------------
@app.post("/ingest")
async def ingest_file(file: UploadFile = File(...)):
    save_path = os.path.join(DOCS_FOLDER, file.filename)
    with open(save_path, "wb") as f:
        f.write(await file.read())
    agent.ingest_file(save_path)
    return {"status": "success", "message": f"{file.filename} ingested."}

@app.post("/query")
async def query(payload: dict):
    question = payload.get("question")
    if not question:
        raise HTTPException(status_code=400, detail="Missing 'question'")
    answer = agent.query(question)
    return {"answer": answer}

@app.post("/rebuild_index")
def rebuild_index():
    agent.vector_node = VectorStoreNode()
    for f in os.listdir(DOCS_FOLDER):
        path = os.path.join(DOCS_FOLDER, f)
        agent.ingest_file(path)
    return {"status": "success", "message": "Index rebuilt."}

# ------------------------------
# Run
# ------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
