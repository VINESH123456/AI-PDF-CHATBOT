import sys
import os

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pdf_processor import get_text_chunks, extract_text_from_pdfs
from src.vector_store import create_vector_store
from src.rag_chain import get_conversational_chain

def test_rag_pipeline():
    sample_pdf_text = """
    --- [Document: sample.pdf | Page 1] ---
    Retrieval-Augmented Generation (RAG) is an architectural framework designed to enhance
    the capabilities of Large Language Models (LLMs) by integrating external information retrieval systems.
    By indexing domain-specific PDF documents into vector databases such as FAISS using embeddings like
    all-MiniLM-L6-v2 from Hugging Face, models like GPT-3.5 Turbo can deliver precise, up-to-date responses.
    """

    print("1. Testing text chunking...")
    chunks = get_text_chunks(sample_pdf_text, chunk_size=150, chunk_overlap=30)
    assert len(chunks) > 0, "Chunking failed: empty chunk list"
    print(f"   Generated {len(chunks)} chunks successfully.")

    print("2. Testing FAISS vector store creation with all-MiniLM-L6-v2 embeddings...")
    vector_store = create_vector_store(chunks)
    assert vector_store is not None, "Vector store creation failed"
    print("   FAISS vector store initialized successfully.")

    print("3. Testing Free Smart Context QA Chain fallback...")
    chain = get_conversational_chain(vector_store, openai_api_key="")
    response = chain.invoke({"question": "What is RAG?"})
    assert "answer" in response, "Response missing answer key"
    assert len(response.get("source_documents", [])) > 0, "No source documents returned"
    print(f"   QA Answer generated successfully:\n   {response['answer'][:120]}...")

    print("[SUCCESS] All RAG component and QA execution unit tests passed cleanly!")

if __name__ == "__main__":
    test_rag_pipeline()
