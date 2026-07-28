# AI PDF CHATBOT (Google Gemini API & RAG System)

An intelligent, user-centric AI application that enables natural language chat with multiple PDF documents using **Google Gemini API**, **Retrieval-Augmented Generation (RAG)**, and **Google Email Authentication**.

---

## 🌟 Key Features

- 🤖 **Google Gemini API Integration**:
  - Powered by **Google Gemini 1.5 Flash** and **Gemini 1.5 Pro** via `langchain-google-genai`.
  - Easy API Key entry in sidebar or via `.env` (`GOOGLE_API_KEY`).
  - Fallback to OpenAI GPT-3.5 Turbo or Free Local FAISS Retrieval.
- 🔐 **Google Email Authentication Login Portal**:
  - Secure session routing protecting document upload & RAG Chatbot features.
  - Supports **Google Email Direct Sign-In** & **One-Click Demo Mode**.
  - Supports **Official Google OAuth 2.0 Consent Flow**.
- 📚 **Multi-PDF Parsing**: Upload single or multiple PDF documents simultaneously.
- 🧬 **Hugging Face Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` for high-speed, accurate local embeddings.
- ⚡ **FAISS VectorStore**: Fast similarity search vector indexing.
- 🎨 **Modern Streamlit Interface**: Dark mode glassmorphic UI with document context drawer.

---

## 🛠️ Setup & Execution

### 1. Set Up Environment & Install Dependencies
```powershell
cd "c:\Users\Admin\OneDrive\Desktop\AI PDF CHATBOT"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Environment Variables (`.env`)
Create a `.env` file from `.env.example`:
```env
GOOGLE_API_KEY=AIzaSyYourGoogleGeminiApiKeyHere
```
*(Get your free Google Gemini API Key at [https://aistudio.google.com/](https://aistudio.google.com/))*

### 3. Launch Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open `http://localhost:8501` in your browser.
