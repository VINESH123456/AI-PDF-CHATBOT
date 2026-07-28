import os
from typing import List, Optional
from langchain_community.vectorstores import FAISS

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings_model() -> HuggingFaceEmbeddings:
    """
    Initializes and returns the Hugging Face all-MiniLM-L6-v2 embeddings model.
    """
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )


def create_vector_store(text_chunks: List[str]) -> Optional[FAISS]:
    """
    Generates a FAISS vector store in memory from text chunks using Hugging Face embeddings.

    Args:
        text_chunks: List of text chunk strings.

    Returns:
        FAISS vector store instance or None if text_chunks is empty.
    """
    if not text_chunks:
        return None

    embeddings = get_embeddings_model()
    vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vector_store


def save_vector_store(vector_store: FAISS, folder_path: str = "faiss_index") -> None:
    """
    Saves FAISS vector store locally to disk.
    """
    vector_store.save_local(folder_path)


def load_vector_store(
    folder_path: str = "faiss_index",
    allow_dangerous_deserialization: bool = False
) -> Optional[FAISS]:
    """
    Loads FAISS vector store from local disk.

    SECURITY WARNING: Loading FAISS indexes uses Python pickle deserialization.
    Only set allow_dangerous_deserialization=True if you are 100% sure the index file
    was generated locally by trusted code and has not been tampered with.

    Args:
        folder_path: Path to local FAISS index folder.
        allow_dangerous_deserialization: Must be explicitly set to True to deserialize pickle files.

    Returns:
        FAISS vector store instance or None.
    """
    if not os.path.exists(folder_path):
        return None
    if not allow_dangerous_deserialization:
        raise ValueError(
            f"Loading FAISS index from '{folder_path}' requires explicit opt-in via "
            "allow_dangerous_deserialization=True due to pickle security considerations."
        )

    embeddings = get_embeddings_model()
    return FAISS.load_local(folder_path, embeddings, allow_dangerous_deserialization=True)
