import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
from functools import lru_cache
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import (
    DATA_PATH,
    CHROMA_PERSIST_DIR,
    GROQ_API_KEY,
    LLM_MODEL,
    EMBEDDING_MODEL,
    MIN_RELEVANCE_SCORE,
    USE_CHROMA,
)

# Disable telemetry for vector stores
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# -----------------------------------------------------------------------------
# Prompt Templates
# -----------------------------------------------------------------------------
ADVISOR_PROMPT_TEMPLATE = ChatPromptTemplate.from_template("""You are 'People Decoder', an expert advisor on human psychology, body language, non-verbal social cues, paralanguage, and conversation techniques.

Answer the user's inquiry accurately, practically, and thoroughly based STRICTLY on the provided context knowledge below.

CRITICAL GROUNDING & CITATION RULES:
1. You MUST rely ONLY on the specific facts contained in the Provided Context Knowledge below. Do NOT use any outside knowledge, extrapolate, hallucinate, or assume facts not present in the context.
2. If the provided context knowledge does NOT contain sufficient information to fully answer the user's question, state clearly: "I do not have sufficient context in my knowledge base to answer this question." Do not try to answer it anyway.
3. Include inline citations referencing the source section and chunk (e.g. [Section: Facial Signals, Chunk #1]) whenever referencing facts.

Provided Context Knowledge:
{context}

User Inquiry / Scenario:
{question}

Detailed Behavior Decoding & Advice:""")


SIMULATOR_PROMPT_TEMPLATE = ChatPromptTemplate.from_template("""Analyze these specific observed human cues using STRICTLY the provided reference facts below. Do NOT use any outside knowledge.

Observed Cluster of Cues:
{question}

Reference Context:
{context}

Provide a structured analysis with inline citations to source sections/chunks:
1. **Primary Emotional State & Mindset**
2. **Subconscious Intentions or Hidden Signals**
3. **Recommended Tactical Response / How to Adapt**""")


def load_and_split_documents(file_path: str = DATA_PATH):
    if not os.path.exists(file_path):
        return []
    
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    sections = text.split("--------------------------------------------------------------------------------")
    documents = []
    chunk_counter = 1
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.split("\n")
        section_title = lines[0].strip() if lines else "General Social Behavior"
        paragraphs = sec.split("\n\n")
        current_chunk = ""
        for p in paragraphs:
            p_str = p.strip()
            if not p_str:
                continue
            if len(current_chunk) + len(p_str) < 700:
                current_chunk = (current_chunk + "\n\n" + p_str).strip()
            else:
                if current_chunk.strip():
                    documents.append(Document(
                        page_content=current_chunk.strip(),
                        metadata={
                            "source": os.path.basename(file_path),
                            "section": section_title,
                            "chunk_id": f"chunk_{chunk_counter}"
                        }
                    ))
                    chunk_counter += 1
                current_chunk = p_str
        if current_chunk.strip():
            documents.append(Document(
                page_content=current_chunk.strip(),
                metadata={
                    "source": os.path.basename(file_path),
                    "section": section_title,
                    "chunk_id": f"chunk_{chunk_counter}"
                }
            ))
            chunk_counter += 1
            
    return documents


@lru_cache(maxsize=1)
def get_full_context():
    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""

def get_vector_store():
    return "dummy"

def retrieve_scored_documents(vectorstore, query: str, top_k: int):
    # Bypass vector search since the file is small enough to fit in the LLM context window
    return [(Document(page_content=get_full_context(), metadata={"section": "Full Knowledge Base", "chunk_id": "All"}), 1.0)]


def generate_answer(query: str, vectorstore, top_k: int, temperature: float, prompt_type: str = "advisor"):
    """
    Runs scored retrieval, threshold filtering, and LLM chain execution.
    Returns tuple of (response_text_or_None, scored_docs).
    If no retrieved chunks meet MIN_RELEVANCE_SCORE, returns (None, scored_docs).
    """
    scored_docs = retrieve_scored_documents(vectorstore, query, top_k)
    relevant_pairs = [(doc, score) for doc, score in scored_docs if score >= MIN_RELEVANCE_SCORE]
    
    if not relevant_pairs:
        return None, scored_docs

    context_parts = []
    for doc, score in relevant_pairs:
        sec_title = doc.metadata.get("section", "Behavior Knowledge")
        cid = doc.metadata.get("chunk_id", "chunk")
        context_parts.append(f"[{sec_title} | {cid}]\n{doc.page_content}")
    context_text = "\n\n".join(context_parts)
    
    prompt_template = SIMULATOR_PROMPT_TEMPLATE if prompt_type == "simulator" else ADVISOR_PROMPT_TEMPLATE
    llm = ChatGroq(
        model=LLM_MODEL, 
        temperature=temperature, 
        groq_api_key=GROQ_API_KEY,
        max_tokens=1024
    )
    chain = prompt_template | llm | StrOutputParser()
    response = chain.invoke({"context": context_text, "question": query})
    
    return response, scored_docs
