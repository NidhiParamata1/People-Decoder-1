from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import sqlite3
from datetime import datetime
import uuid

from config import DATA_PATH, LLM_MODEL, EMBEDDING_MODEL, MIN_RELEVANCE_SCORE
from rag_core import get_vector_store, generate_answer, get_full_context

app = FastAPI(title="People Decoder API")

# --- SQLite Setup ---
DB_PATH = "chat_history.db"

# Create a single global connection
DB_CONN = sqlite3.connect(DB_PATH, check_same_thread=False)
DB_CONN.row_factory = sqlite3.Row

def init_db():
    c = DB_CONN.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TIMESTAMP
                 )''')
    c.execute('''CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT,
                    role TEXT,
                    content TEXT,
                    timestamp TIMESTAMP,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                 )''')
    DB_CONN.commit()

init_db()

# --- Models ---
class SessionCreate(BaseModel):
    title: str = "New Chat"

class QueryRequest(BaseModel):
    query: str
    top_k: int = 4
    temperature: float = 0.2
    session_id: Optional[str] = None

class SimulateRequest(BaseModel):
    cues: List[str]
    top_k: int = 4
    temperature: float = 0.2
    session_id: Optional[str] = None

@app.post("/api/chat")
async def chat_endpoint(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
        
    vs = get_vector_store()
    if vs is None:
        raise HTTPException(status_code=500, detail="Vector store not initialized")
        
    response, scored_docs = generate_answer(
        query=req.query.strip(),
        vectorstore=vs,
        top_k=req.top_k,
        temperature=req.temperature,
        prompt_type="advisor"
    )
    
    docs_info = []
    for doc, score in scored_docs:
        docs_info.append({
            "section": doc.metadata.get("section", "General"),
            "chunk_id": doc.metadata.get("chunk_id", "chunk"),
            "score": score,
            "content": doc.page_content,
            "met_threshold": score >= MIN_RELEVANCE_SCORE
        })
        
    if req.session_id:
        # Save user message
        DB_CONN.execute("INSERT INTO messages (id, session_id, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
                     (str(uuid.uuid4()), req.session_id, "user", req.query.strip(), datetime.now()))
        # Save AI message
        DB_CONN.execute("INSERT INTO messages (id, session_id, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
                     (str(uuid.uuid4()), req.session_id, "ai", response, datetime.now()))
        DB_CONN.commit()

    return {
        "response": response,
        "docs": docs_info,
        "min_score": MIN_RELEVANCE_SCORE
    }

@app.post("/api/simulate")
async def simulate_endpoint(req: SimulateRequest):
    if not req.cues:
        raise HTTPException(status_code=400, detail="No cues provided")
        
    query = f"Analyze the following combination of observed body language and vocal cues: {', '.join(req.cues)}. What emotional state, attitude, or psychological condition does this indicate, and how should I adjust my interaction?"
    
    vs = get_vector_store()
    if vs is None:
        raise HTTPException(status_code=500, detail="Vector store not initialized")
        
    response, scored_docs = generate_answer(
        query=query,
        vectorstore=vs,
        top_k=req.top_k,
        temperature=req.temperature,
        prompt_type="simulator"
    )
    
    docs_info = []
    for doc, score in scored_docs:
        docs_info.append({
            "section": doc.metadata.get("section", "General"),
            "chunk_id": doc.metadata.get("chunk_id", "chunk"),
            "score": score,
            "content": doc.page_content,
            "met_threshold": score >= MIN_RELEVANCE_SCORE
        })
        
    if req.session_id:
        # Save user message
        DB_CONN.execute("INSERT INTO messages (id, session_id, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
                     (str(uuid.uuid4()), req.session_id, "user", "Simulated Cues: " + ", ".join(req.cues), datetime.now()))
        # Save AI message
        DB_CONN.execute("INSERT INTO messages (id, session_id, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
                     (str(uuid.uuid4()), req.session_id, "ai", response, datetime.now()))
        DB_CONN.commit()

    return {
        "response": response,
        "docs": docs_info,
        "min_score": MIN_RELEVANCE_SCORE
    }

@app.get("/api/reference")
async def reference_endpoint():
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="Knowledge base not found")
        
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw_content = f.read()
        
    sections = []
    for sec in raw_content.split("SECTION "):
        if not sec.strip():
            continue
        lines = sec.strip().split("\n")
        title = lines[0]
        body = "\n".join(lines[1:])
        sections.append({"title": title, "body": body})
        
    return {"sections": sections}

@app.post("/api/reindex")
async def reindex_endpoint():
    get_full_context.cache_clear()
    return {"status": "success", "message": "Cache cleared & Vector database re-indexed!"}

@app.get("/api/config")
async def config_endpoint():
    vs = get_vector_store()
    vs_label = "ChromaDB (persistent)" if vs and type(vs).__name__ == "Chroma" else "In-Memory (fallback)"
    
    return {
        "llm_model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "vector_store": vs_label,
        "min_relevance_score": MIN_RELEVANCE_SCORE
    }

# --- Session Endpoints ---
@app.post("/api/sessions")
async def create_session(req: SessionCreate):
    session_id = str(uuid.uuid4())
    DB_CONN.execute("INSERT INTO sessions (id, title, created_at) VALUES (?, ?, ?)",
                 (session_id, req.title, datetime.now()))
    DB_CONN.commit()
    return {"id": session_id, "title": req.title}

@app.get("/api/sessions")
async def get_sessions():
    cur = DB_CONN.execute("SELECT * FROM sessions ORDER BY created_at DESC")
    sessions = [dict(row) for row in cur.fetchall()]
    return {"sessions": sessions}

@app.get("/api/sessions/{session_id}")
async def get_session_messages(session_id: str):
    cur = DB_CONN.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp ASC", (session_id,))
    messages = [dict(row) for row in cur.fetchall()]
    return {"messages": messages}

# Mount static files
app.mount("/", StaticFiles(directory="static", html=True), name="static")
