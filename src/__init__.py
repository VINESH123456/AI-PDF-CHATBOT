import sys
import os

# Ensure current package directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pdf_processor import extract_text_from_pdfs, get_text_chunks
from src.vector_store import create_vector_store, get_embeddings_model
from src.rag_chain import get_conversational_chain, FreeSmartContextChain
from src.auth import (
    init_auth_session_state,
    is_valid_gmail,
    login_with_email,
    get_google_auth_url,
    handle_google_oauth_callback,
    logout
)

__all__ = [
    "extract_text_from_pdfs",
    "get_text_chunks",
    "create_vector_store",
    "get_embeddings_model",
    "get_conversational_chain",
    "FreeSmartContextChain",
    "init_auth_session_state",
    "is_valid_gmail",
    "login_with_email",
    "get_google_auth_url",
    "handle_google_oauth_callback",
    "logout"
]
