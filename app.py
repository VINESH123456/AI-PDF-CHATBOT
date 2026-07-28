import os
import sys
import streamlit as st

# Ensure project root is in sys.path for clean module imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

from src.pdf_processor import extract_text_from_pdfs, get_text_chunks
from src.vector_store import create_vector_store
from src.rag_chain import get_conversational_chain
from src.auth import (
    init_auth_session_state,
    login_with_demo_email,
    get_google_auth_url,
    handle_google_oauth_callback,
    logout
)

# Load environment variables if available
load_dotenv()

# Set Streamlit page configuration
st.set_page_config(
    page_title="AI PDF Chatbot | Google Gemini RAG",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern glassmorphism & visual polish
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main Container Padding */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Login Container Centered Card */
    .login-wrapper {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 2rem 1rem;
    }

    .login-card {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.95));
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 2.5rem;
        max-width: 480px;
        width: 100%;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
        text-align: center;
    }

    .login-title {
        background: linear-gradient(90deg, #4285F4, #8B5CF6, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .login-subtitle {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-bottom: 1.8rem;
    }

    /* Google Sign-In Button Styling */
    .google-btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background-color: #FFFFFF;
        color: #1F2937;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        text-decoration: none;
        width: 100%;
        border: 1px solid #E5E7EB;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        transition: all 0.2s ease-in-out;
        margin-bottom: 1.2rem;
    }

    .google-btn:hover {
        background-color: #F9FAFB;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25);
        transform: translateY(-1px);
    }

    .google-icon {
        width: 20px;
        height: 20px;
        margin-right: 10px;
    }

    /* User Profile Sidebar Badge */
    .user-profile-box {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 0.9rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }

    .user-avatar {
        width: 42px;
        height: 42px;
        border-radius: 50%;
        border: 2px solid #4285F4;
    }

    .user-info-name {
        color: #F8FAFC;
        font-weight: 600;
        font-size: 0.95rem;
        line-height: 1.2;
    }

    .user-info-email {
        color: #94A3B8;
        font-size: 0.78rem;
    }

    .auth-badge-verified {
        display: inline-block;
        background: rgba(34, 197, 94, 0.15);
        color: #4ADE80;
        border: 1px solid rgba(34, 197, 94, 0.3);
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-top: 0.2rem;
    }

    .auth-badge-guest {
        display: inline-block;
        background: rgba(234, 179, 8, 0.15);
        color: #FACC15;
        border: 1px solid rgba(234, 179, 8, 0.3);
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-top: 0.2rem;
    }

    /* Hero Header */
    .hero-header {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.8));
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
    }

    .hero-title {
        background: linear-gradient(90deg, #4285F4, #34A853, #FBBC05, #EA4335);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.3rem;
        font-weight: 700;
        margin: 0;
    }

    .hero-subtitle {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    /* Badges */
    .tech-badge {
        display: inline-block;
        background: rgba(66, 133, 244, 0.15);
        color: #60A5FA;
        border: 1px solid rgba(66, 133, 244, 0.3);
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-top: 0.6rem;
    }

    /* Source Box */
    .source-box {
        background: rgba(15, 23, 42, 0.6);
        border-left: 3px solid #4285F4;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-top: 0.5rem;
        font-size: 0.85rem;
        color: #CBD5E1;
    }

    /* Sidebar Clean Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize Streamlit session state variables."""
    init_auth_session_state()
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []
    if "pdf_metadata" not in st.session_state:
        st.session_state.pdf_metadata = {}


def render_login_portal():
    """Renders the Login Portal UI with clear OAuth vs Guest Access choices."""
    client_id = os.getenv("GOOGLE_CLIENT_ID", "")
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "")
    redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8501")

    if client_id and client_secret:
        handle_google_oauth_callback(client_id, client_secret, redirect_uri)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="login-wrapper">
            <div class="login-card">
                <div style="font-size: 3.5rem; margin-bottom: 0.5rem;">📄✨</div>
                <h1 class="login-title">AI PDF Chatbot</h1>
                <p class="login-subtitle">Sign in to access natural language document intelligence & Google Gemini RAG Search</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.auth_error:
            st.error(st.session_state.auth_error)

        tab1, tab2 = st.tabs(["🔑 Official Google OAuth 2.0", "🧪 Demo / Guest Quick Access"])

        with tab1:
            st.write("Sign in with your verified Google Account identity:")
            if client_id and client_secret:
                auth_url = get_google_auth_url(client_id, redirect_uri)
                st.markdown(f"""
                <a href="{auth_url}" target="_self" class="google-btn">
                    <svg class="google-icon" viewBox="0 0 24 24">
                        <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                        <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                        <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"/>
                        <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"/>
                    </svg>
                    Sign in with Google Account (Verified)
                </a>
                """, unsafe_allow_html=True)
            else:
                st.info("ℹ️ To enable official Google OAuth 2.0 verification, set `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` in your `.env` file.")
                st.caption("You can use the **Demo / Guest Quick Access** tab for local testing.")

        with tab2:
            st.caption("⚠️ **Notice**: Demo/Guest mode is for local testing. It does not perform email ownership verification.")
            email_input = st.text_input("Demo Email Address", placeholder="guest@gmail.com")
            name_input = st.text_input("Display Name (Optional)", placeholder="Alex Morgan")

            if st.button("🚀 Continue in Demo/Guest Mode", use_container_width=True, type="primary"):
                if login_with_demo_email(email_input, name_input):
                    st.rerun()

            st.divider()
            if st.button("✨ One-Click Demo Access", use_container_width=True):
                login_with_demo_email("demo.user@gmail.com", "Demo User")
                st.rerun()


def handle_user_query(user_question: str, provider: str, google_api_key: str, openai_api_key: str, model_name: str):
    """Processes user query through Conversational RAG chain and appends response."""
    if not st.session_state.vector_store:
        st.warning("⚠️ Please upload and process at least one PDF document first!")
        return

    # Ensure conversation chain is initialized
    if not st.session_state.conversation:
        st.session_state.conversation = get_conversational_chain(
            vector_store=st.session_state.vector_store,
            provider=provider,
            google_api_key=google_api_key,
            openai_api_key=openai_api_key,
            model_name=model_name
        )

    try:
        with st.spinner("🧠 Searching vector store & generating answer..."):
            chain = st.session_state.conversation
            if hasattr(chain, "invoke"):
                response = chain.invoke({"question": user_question})
            else:
                response = chain({"question": user_question})

            answer = response.get("answer", response.get("result", ""))
            source_docs = response.get("source_documents", [])
            warning = response.get("warning") or getattr(chain, "warning_msg", None)

            if warning:
                st.toast(f"⚠️ {warning}", icon="⚠️")

            sources_text = []
            if source_docs:
                for idx, doc in enumerate(source_docs, start=1):
                    snippet = doc.page_content[:300].replace("\n", " ") + "..."
                    sources_text.append(f"**Retrieved Context Snippet {idx}:**\n{snippet}")

            st.session_state.chat_history.append({
                "role": "user",
                "content": user_question
            })
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources_text
            })
    except (ValueError, KeyError, AttributeError, Exception) as e:
        st.error(f"Error generating answer: {e}")


def main():
    init_session_state()

    # --- SESSION PROTECTION ---
    if not st.session_state.get("authenticated", False):
        render_login_portal()
        return

    # --- SIDEBAR (AUTHENTICATED) ---
    with st.sidebar:
        is_verified = st.session_state.get("is_verified", False)
        auth_badge_html = '<span class="auth-badge-verified">🟢 Verified Google Account</span>' if is_verified else '<span class="auth-badge-guest">🟡 Demo / Guest Session</span>'

        # User Profile Header
        st.markdown(f"""
        <div class="user-profile-box">
            <img src="{st.session_state.user_picture}" class="user-avatar" alt="Avatar"/>
            <div>
                <div class="user-info-name">{st.session_state.user_name}</div>
                <div class="user-info-email">{st.session_state.user_email}</div>
                {auth_badge_html}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔴 Logout", use_container_width=True):
            logout()
            st.rerun()

        st.divider()

        st.title("⚙️ RAG Engine & Model Settings")

        # LLM Provider Selector
        llm_choice = st.selectbox(
            "Select LLM Model Provider:",
            options=[
                "Google Gemini 1.5 Flash (Recommended)",
                "Google Gemini 1.5 Pro",
                "OpenAI GPT-3.5 Turbo",
                "Free Local FAISS Search"
            ],
            index=0
        )

        provider = "google"
        model_name = "gemini-1.5-flash"

        if "Gemini 1.5 Flash" in llm_choice:
            provider = "google"
            model_name = "gemini-1.5-flash"
        elif "Gemini 1.5 Pro" in llm_choice:
            provider = "google"
            model_name = "gemini-1.5-pro"
        elif "OpenAI" in llm_choice:
            provider = "openai"
            model_name = "gpt-3.5-turbo"
        else:
            provider = "free"
            model_name = "free"

        # API Key Inputs
        env_gkey = os.getenv("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY", ""))
        google_api_key = st.text_input(
            "Google Gemini API Key",
            value=env_gkey,
            type="password",
            help="Get a free Gemini API Key at https://aistudio.google.com/"
        )

        env_okey = os.getenv("OPENAI_API_KEY", "")
        openai_api_key = st.text_input(
            "OpenAI API Key (Optional)",
            value=env_okey,
            type="password",
            help="Optional API key for GPT-3.5 Turbo."
        )

        st.divider()

        # PDF Upload Section
        st.subheader("📚 PDF Document Upload")
        pdf_docs = st.file_uploader(
            "Select one or multiple PDF files:",
            accept_multiple_files=True,
            type=["pdf"],
            help="Upload your target PDF files to convert into vector embeddings."
        )

        # Process Button
        if st.button("🚀 Process Documents", use_container_width=True, type="primary"):
            if not pdf_docs:
                st.error("Please select at least one PDF file.")
            else:
                with st.spinner("📄 Extracting text & page structures from PDFs..."):
                    extraction_res = extract_text_from_pdfs(pdf_docs)
                    if isinstance(extraction_res, tuple):
                        raw_text = extraction_res[0]
                        pdf_metadata = extraction_res[1] if len(extraction_res) > 1 else {}
                    else:
                        raw_text = extraction_res
                        pdf_metadata = {}
                    st.session_state.pdf_metadata = pdf_metadata

                if not raw_text or not raw_text.strip():
                    st.error("Could not extract text from the uploaded PDF(s). The PDF might be scanned or image-only.")
                else:
                    with st.spinner("✂️ Splitting text into semantic chunks..."):
                        text_chunks = get_text_chunks(raw_text)

                    st.info(f"Successfully generated **{len(text_chunks)}** text chunks from {len(pdf_docs)} file(s).")

                    with st.spinner("🧬 Computing embeddings (`all-MiniLM-L6-v2`) & indexing in FAISS..."):
                        vector_store = create_vector_store(text_chunks)
                        st.session_state.vector_store = vector_store
                        st.session_state.processed_files = [f.name for f in pdf_docs]

                        # Instantiate RAG chain
                        chain_obj = get_conversational_chain(
                            vector_store=vector_store,
                            provider=provider,
                            google_api_key=google_api_key,
                            openai_api_key=openai_api_key,
                            model_name=model_name
                        )
                        st.session_state.conversation = chain_obj

                        warning = getattr(chain_obj, "warning_msg", None)
                        if warning:
                            st.warning(f"ℹ️ {warning}")

                    st.success("✅ Vector Store & RAG Engine initialized and ready!")

        st.divider()

        # Processed Files Status
        if st.session_state.processed_files:
            st.markdown("### 📂 Indexed Documents")
            for fname in st.session_state.processed_files:
                meta = st.session_state.pdf_metadata.get(fname, {})
                pages = meta.get("total_pages", "?")
                st.markdown(f"- 📄 `{fname}` ({pages} pages)")

        # Clear Memory Button
        if st.button("🧹 Clear Chat Memory", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.conversation = None
            st.success("Conversation history cleared.")

        st.divider()
        st.markdown("### 💡 Architecture Overview")
        st.caption("""
        - **Auth**: Google OAuth 2.0 (Verified) / Demo Guest
        - **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
        - **Vector Store**: FAISS (In-Memory)
        - **LLM Engine**: Google Gemini API (`gemini-1.5-flash` / `gemini-1.5-pro`)
        """)

    # --- MAIN CONTENT AREA ---
    st.markdown("""
    <div class="hero-header">
        <h1 class="hero-title">AI PDF Chatbot</h1>
        <p class="hero-subtitle">Intelligent Natural Language Document Search & Question Answering powered by Google Gemini API & RAG</p>
        <div>
            <span class="tech-badge">Google Gemini API</span>
            <span class="tech-badge">Google OAuth 2.0</span>
            <span class="tech-badge">FAISS VectorStore</span>
            <span class="tech-badge">all-MiniLM-L6-v2</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Display Chat Messages from History
    if not st.session_state.chat_history:
        if st.session_state.vector_store:
            st.info("💡 **Your document is ready!** Ask any question in the chat box below (e.g. *'Summarize the key points'*, *'What does this document discuss about X?'*).")
        else:
            st.info("👈 **Get Started**: Upload your PDF document(s) in the sidebar on the left and click **🚀 Process Documents**.")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("🔍 View Retrieved PDF Context Snippets"):
                    for src in message["sources"]:
                        st.markdown(f"<div class='source-box'>{src}</div>", unsafe_allow_html=True)

    # User Query Input
    user_input = st.chat_input("Ask a question about your uploaded PDF documents...")
    if user_input:
        handle_user_query(user_input, provider, google_api_key, openai_api_key, model_name)
        st.rerun()


if __name__ == "__main__":
    main()
