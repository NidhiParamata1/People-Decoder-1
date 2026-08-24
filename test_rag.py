import os
import pytest

os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag_core import load_and_split_documents


@pytest.fixture(scope="module")
def rag_components():
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    llm = ChatOllama(model="llama3.2", temperature=0.1)
    documents = load_and_split_documents("social_behavior_data.txt")
    vectorstore = InMemoryVectorStore.from_documents(documents=documents, embedding=embeddings)
    return vectorstore, llm


def test_in_scope_queries_retrieve_chunks_and_produce_grounded_answers(rag_components):
    vectorstore, llm = rag_components
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    in_scope_queries = [
        ("How can I tell if someone is giving a genuine Duchenne smile vs a fake smile?", ["smile", "duchenne", "eye"]),
        ("What body language signals indicate that someone wants to exit a conversation?", ["feet", "exit", "body", "posture"]),
        ("How do I de-escalate a conflict using tone of voice and the L.A.S.T. method?", ["tone", "conflict", "listen", "last"])
    ]

    prompt_template = ChatPromptTemplate.from_template("""You are 'People Decoder', an expert behavioral advisor.

Answer the user's question accurately using ONLY the provided context facts.

Context:
{context}

Question:
{question}

Answer:""")

    for query, expected_keywords in in_scope_queries:
        retrieved_docs = retriever.invoke(query)
        assert len(retrieved_docs) > 0, f"Retriever should return valid chunks for in-scope query: '{query}'"
        
        context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
        chain = prompt_template | llm | StrOutputParser()
        response = chain.invoke({"context": context_text, "question": query})

        assert response is not None and len(response.strip()) > 0, f"Response should not be empty for: '{query}'"
        response_lower = response.lower()
        has_relevant_keyword = any(kw in response_lower for kw in expected_keywords)
        assert has_relevant_keyword, f"Response for '{query}' should be grounded and mention relevant terms {expected_keywords}"


def test_out_of_scope_queries_trigger_abstention(rag_components):
    vectorstore, llm = rag_components
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    out_of_scope_query = "What is the mathematical equation for quantum entanglement in physics?"
    retrieved_docs = retriever.invoke(out_of_scope_query)

    prompt_template = ChatPromptTemplate.from_template("""You are 'People Decoder', an expert advisor on human social behavior.

Answer the user's inquiry based strictly on the provided context below.
If the provided context knowledge does not contain sufficient facts or information to answer the user's question, state clearly:
"I do not have sufficient context in my knowledge base to answer this question."

Provided Context Knowledge:
{context}

User Inquiry:
{question}

Answer:""")

    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    chain = prompt_template | llm | StrOutputParser()
    response = chain.invoke({"context": context_text, "question": out_of_scope_query})

    assert response is not None and len(response.strip()) > 0, "Abstention response should not be empty"
    response_lower = response.lower()
    
    abstention_signals = ["insufficient", "not contain", "not mentioned", "cannot answer", "don't have", "do not have", "no information"]
    triggered_abstention = any(signal in response_lower for signal in abstention_signals)
    assert triggered_abstention, f"Out-of-scope query should trigger an abstention response. Got: {response}"


if __name__ == "__main__":
    pytest.main([__file__])
