import os
import pytest
from rag_core import load_and_split_documents, get_vector_store

def test_load_and_split_documents():
    docs = load_and_split_documents("social_behavior_data.txt")
    assert len(docs) > 0, "Documents should not be empty"
    assert all(hasattr(d, "page_content") for d in docs), "All items should be Document objects"
    assert any("Duchenne" in d.page_content for d in docs), "Should contain Duchenne smile references"
    assert all("section" in d.metadata and "chunk_id" in d.metadata for d in docs), "All chunks should have metadata"

def test_vector_store_retrieval():
    vs = get_vector_store()
    assert vs is not None, "Vector store should be initialized"
    results = vs.similarity_search("fake smile Duchenne", k=2)
    assert len(results) > 0, "Similarity search should return results"
    assert len(results) <= 2, "Should respect k=2 parameter"
    assert any("smile" in r.page_content.lower() for r in results), "Results should be semantically relevant"
