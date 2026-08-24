import os

# -----------------------------------------------------------------------------
# Configuration Constants
# -----------------------------------------------------------------------------
DATA_PATH = os.getenv("DATA_PATH", "social_behavior_data.txt")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large")
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.55"))
USE_CHROMA = os.getenv("USE_CHROMA", "true").lower() == "true"
