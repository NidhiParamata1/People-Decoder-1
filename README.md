# People Decoder

**People Decoder** is an intelligent behavioral advice and non-verbal signal analysis web application powered by Retrieval-Augmented Generation (RAG). It combines domain knowledge on human body language, facial expressions, paralanguage, and social conversation frameworks with ChromaDB vector search and local LLM inference.

---

## 🎯 Problem Statement & Intended Users

### Problem
Interpersonal interactions and social cues can often be ambiguous or difficult to interpret in real-time. Recognizing non-verbal signals—such as micro-expressions, posture changes, or vocal tone shifts—can dramatically improve communication effectiveness, rapport building, and conflict de-escalation.

### Intended Users
- **Professionals & Communicators**: Anyone seeking actionable, research-backed insights into non-verbal signals and behavioral dynamics.
- **Students & Researchers**: Learners exploring body language frameworks, micro-expression decoding, and conversation techniques.

### Data Provenance & Knowledge Base
The application relies on curated behavioral facts and guidelines stored in `social_behavior_data.txt`. This knowledge base aggregates established psychological principles, body language signals (such as genuine Duchenne vs. non-Duchenne smiles, pacifying gestures, and vocal paralanguage), and conflict management frameworks (e.g., L.A.S.T. method).

### Limitations & Safe-Use Boundaries
> [!IMPORTANT]
> **Disclaimer & Boundary Notice**
> - **Educational & Advisory Tool**: People Decoder provides informational suggestions based on text data; it is **not** a psychological or clinical diagnostic tool.
> - **Context Matters**: Non-verbal cues must be evaluated in clusters and in context rather than as isolated absolute truths.
> - **No Medical / Diagnostic Claims**: Do not use this application for medical diagnosis, clinical mental health evaluations, or legal determinations.

---

## ⚙️ Prerequisites

Before running the application, ensure you have the following installed on your system:
- **Python**: Version `3.9` or higher
- **Ollama**: Local AI runner ([ollama.com](https://ollama.com))

---

## 🦙 Ollama Model Setup

Pull the required LLM and embedding models using Ollama:

```bash
ollama pull llama3.2
ollama pull mxbai-embed-large
```

- `llama3.2`: Lightweight, high-performance local LLM for generating behavioral advice.
- `mxbai-embed-large`: State-of-the-art text embedding model optimized for retrieval tasks.

---

## 📥 Installation & Running

### 🛠️ Development Setup & Virtual Environment
Create and activate a virtual environment:
```bash
# Create a virtual environment
python3 -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate on Linux/macOS
source venv/bin/activate
```

### Running the Application
1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the FastAPI Server**:
   ```bash
   uvicorn main:app --reload
   ```

   Once launched, access the application in your browser at `http://127.0.0.1:8000`.

---

## 🧪 Testing

Execute unit and evaluation test suites using `pytest`:

```bash
pytest
```

The test suite validates:
- **Document Chunking & Vector Store (`test_chroma.py`)**: Tests Chroma vector store creation, embedding persistence, and similarity search.
- **RAG Pipeline (`test_rag.py`)**: Tests in-scope grounding and generation processes.

---

## 🏗️ System Architecture

The architecture implements a modular, local Retrieval-Augmented Generation (RAG) pipeline:

1. **Data Processing & Storage**: `social_behavior_data.txt` is split into structured document sections. Text chunks are embedded using local models and indexed in a persistent `ChromaDB` vector database.
2. **Retrieval**: When a user inputs a query or selects a behavioral cue cluster in the Simulator, the retriever fetches the most relevant document chunks from the vector database.
3. **Generation**: The context is fed into a local LLM via LangChain, strictly grounding the generation based on the retrieved facts.
4. **FastAPI Backend**: The REST API coordinates the interaction between the frontend, the vector database, and the local LLM.
5. **Static Frontend**: A responsive, vanilla HTML/CSS/JS frontend application provides the chat interface and simulator dashboard.
