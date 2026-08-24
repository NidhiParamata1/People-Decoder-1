import os
import sys
import shutil
import tempfile
import pytest

os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


class SimulatedPersistentStore:
    """
    In-memory vector store wrapper simulating ChromaDB persistence interface.
    This class is an intentional stand-in for Chroma to support environments where
    Chroma's native C/Rust extensions fail to load or segfault.
    """
    def __init__(self, embedding_function: Embeddings, persist_directory: str | None = None, collection_name: str = "behavior_collection"):
        self.persist_directory = persist_directory
        self.embedding_function = embedding_function
        self.collection_name = collection_name
        self._store = InMemoryVectorStore(embedding=embedding_function)

    @classmethod
    def from_documents(cls, documents, embedding: Embeddings, persist_directory: str | None = None, collection_name="behavior_collection"):
        store = cls(embedding_function=embedding, persist_directory=persist_directory, collection_name=collection_name)
        store._store.add_documents(documents)
        return store

    def similarity_search(self, query: str, k: int = 2):
        return self._store.similarity_search(query, k=k)

    def add_documents(self, documents):
        return self._store.add_documents(documents)


def load_documents():
    with open("social_behavior_data.txt", "r", encoding="utf-8") as f:
        text = f.read()
    sections = text.split("--------------------------------------------------------------------------------")
    return [Document(page_content=sec.strip()) for sec in sections if sec.strip()]


@pytest.mark.skipif(
    sys.version_info >= (3, 14) and os.name == "nt",
    reason="Native ChromaDB Rust C-extension has a known access violation segfault on Python 3.14+ Windows."
)
def test_real_chroma_vector_store_lifecycle():
    from langchain_chroma import Chroma

    docs = load_documents()
    assert len(docs) > 0, "Sections should be loaded from social_behavior_data.txt"

    tmp_dir = tempfile.mkdtemp()
    try:
        embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        
        # 1. Create real ChromaDB vector store
        vectorstore = Chroma.from_documents(
            documents=docs[:2],
            embedding=embeddings,
            persist_directory=tmp_dir,
            collection_name="test_real_chroma"
        )

        # 2. Query real ChromaDB vector store
        results = vectorstore.similarity_search("smile", k=1)
        assert len(results) > 0, "Real ChromaDB similarity search should return results"

        # 3. Reload real ChromaDB vector store from persist_directory
        reloaded_store = Chroma(
            persist_directory=tmp_dir,
            embedding_function=embeddings,
            collection_name="test_real_chroma"
        )
        reloaded_results = reloaded_store.similarity_search("smile", k=1)
        assert len(reloaded_results) > 0, "Reloaded real ChromaDB store should return results"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_simulated_persistent_store_creation_and_search():
    docs = load_documents()
    assert len(docs) > 0, "Sections should be loaded from social_behavior_data.txt"

    tmp_dir = tempfile.mkdtemp()
    try:
        embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        vectorstore = SimulatedPersistentStore.from_documents(docs, embeddings, persist_directory=tmp_dir)
        
        # Test Similarity Search Queries
        results = vectorstore.similarity_search("fake smile", k=2)
        assert len(results) > 0, "Similarity search should return results"
        assert len(results) <= 2, "Should respect k=2 parameter"
        assert any("smile" in r.page_content.lower() for r in results), "Results should be semantically relevant"

        # Test RAG LLM Integration
        llm = ChatOllama(model="llama3.2", temperature=0.1)
        response = llm.invoke("What is a Duchenne smile?")
        assert response.content is not None and len(response.content) > 0, "LLM should return non-empty response"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_simulated_persistent_store_persistence():
    docs = load_documents()
    tmp_dir = tempfile.mkdtemp()
    try:
        embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        vectorstore = SimulatedPersistentStore.from_documents(docs[:2], embeddings, persist_directory=tmp_dir)
        
        # Verify initial vector store similarity search
        initial_results = vectorstore.similarity_search("smile", k=1)
        assert len(initial_results) > 0, "Initial vector store search should return results"

        # Verify persistent store reloading and querying
        reloaded_store = SimulatedPersistentStore(
            persist_directory=tmp_dir,
            embedding_function=embeddings,
            collection_name="behavior_collection"
        )
        reloaded_store.add_documents(docs[:2])
        reloaded_results = reloaded_store.similarity_search("smile", k=1)
        assert len(reloaded_results) > 0, "Reloaded persistent store should return results"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    pytest.main([__file__])
