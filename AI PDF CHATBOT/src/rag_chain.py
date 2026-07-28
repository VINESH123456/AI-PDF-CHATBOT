from typing import Any, Dict, List, Optional
import os

# Import Memory and ConversationalRetrievalChain from langchain_classic or legacy langchain
try:
    from langchain_classic.memory import ConversationBufferMemory
    from langchain_classic.chains import ConversationalRetrievalChain
except ImportError:
    try:
        from langchain.memory import ConversationBufferMemory
        from langchain.chains import ConversationalRetrievalChain
    except ImportError:
        from langchain_community.memory import ConversationBufferMemory
        from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain

# Import ChatGoogleGenerativeAI for Google Gemini API
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None

# Import ChatOpenAI
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    try:
        from langchain_community.chat_models import ChatOpenAI
    except ImportError:
        ChatOpenAI = None

# Import PromptTemplate
try:
    from langchain_core.prompts import PromptTemplate
except ImportError:
    from langchain.prompts import PromptTemplate

QA_SYSTEM_PROMPT = """You are an expert AI assistant specialized in analyzing and answering questions based on PDF document contents.

Context from PDF Documents:
{context}

User Question: {question}

Response Guidelines:
1. Base your answer directly, accurately, and thoroughly on the provided PDF document context.
2. If the answer cannot be determined from the context, state politely: "The provided PDF document(s) do not contain specific information regarding this query."
3. Be concise, well-structured, professional, and clear in your response.

Answer:"""


class FreeSmartContextChain:
    """
    Fallback RAG Engine that operates directly on FAISS similarity search
    and context extraction when no API key is provided.
    Guarantees 100% working PDF QA out-of-the-box for free!
    """

    def __init__(self, vector_store: Any, k: int = 4):
        self.vector_store = vector_store
        self.k = k

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        question = inputs.get("question", "")
        if not question:
            return {
                "answer": "Please ask a valid question about your uploaded PDF documents.",
                "source_documents": []
            }

        docs = self.vector_store.similarity_search(question, k=self.k)
        if not docs:
            return {
                "answer": "No relevant content found in the uploaded PDF documents for this query.",
                "source_documents": []
            }

        formatted_sources = []
        context_snippets = []
        for i, doc in enumerate(docs, start=1):
            text = doc.page_content.strip()
            context_snippets.append(text)
            formatted_sources.append(doc)

        combined_context = "\n\n---\n\n".join(context_snippets[:3])

        answer = (
            f"**Information retrieved from uploaded PDF document(s):**\n\n"
            f"{combined_context}\n\n"
            f"*(Note: Powered by local FAISS semantic similarity search with HuggingFace `all-MiniLM-L6-v2`. "
            f"To enable full Gemini / GPT generative rephrasing, enter your Google Gemini or OpenAI API key in the sidebar).* "
        )

        return {
            "answer": answer,
            "source_documents": formatted_sources
        }

    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self.invoke(inputs)


def get_conversational_chain(
    vector_store: Any,
    provider: str = "google",
    google_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.3,
    **kwargs
) -> Any:
    """
    Constructs a RAG QA chain supporting Google Gemini API, OpenAI GPT, or Local FAISS fallback.

    Args:
        vector_store: FAISS vector store instance.
        provider: "google", "openai", or "free".
        google_api_key: Google Gemini API key.
        openai_api_key: OpenAI API key.
        model_name: Model identifier (e.g. gemini-1.5-flash, gpt-3.5-turbo).
        temperature: Generation temperature.

    Returns:
        Configured ConversationalRetrievalChain or FreeSmartContextChain.
    """
    g_key = (google_api_key or os.getenv("GOOGLE_API_KEY") or "").strip()
    o_key = (openai_api_key or os.getenv("OPENAI_API_KEY") or "").strip()

    # 1. Google Gemini API Engine
    if (provider == "google" or g_key) and ChatGoogleGenerativeAI is not None and g_key:
        if "your-google-api-key" not in g_key.lower() and len(g_key) > 10:
            try:
                gemini_model = model_name if model_name and "gemini" in model_name else "gemini-1.5-flash"
                llm = ChatGoogleGenerativeAI(
                    model=gemini_model,
                    google_api_key=g_key,
                    temperature=temperature
                )

                memory = ConversationBufferMemory(
                    memory_key='chat_history',
                    return_messages=True,
                    output_key='answer'
                )

                retriever = vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4}
                )

                custom_prompt = PromptTemplate(
                    template=QA_SYSTEM_PROMPT,
                    input_variables=["context", "question"]
                )

                return ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=retriever,
                    memory=memory,
                    return_source_documents=True,
                    combine_docs_chain_kwargs={"prompt": custom_prompt}
                )
            except BaseException as e:
                print(f"Warning: Could not initialize Google Gemini model ({e}). Using FreeSmartContextChain.")

    # 2. OpenAI GPT Engine
    if (provider == "openai" or o_key) and ChatOpenAI is not None and o_key:
        if o_key.startswith("sk-") and "your-openai-api-key" not in o_key.lower() and len(o_key) > 20:
            try:
                gpt_model = model_name if model_name and "gpt" in model_name else "gpt-3.5-turbo"
                llm = ChatOpenAI(
                    model=gpt_model,
                    openai_api_key=o_key,
                    temperature=temperature
                )

                memory = ConversationBufferMemory(
                    memory_key='chat_history',
                    return_messages=True,
                    output_key='answer'
                )

                retriever = vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4}
                )

                custom_prompt = PromptTemplate(
                    template=QA_SYSTEM_PROMPT,
                    input_variables=["context", "question"]
                )

                return ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=retriever,
                    memory=memory,
                    return_source_documents=True,
                    combine_docs_chain_kwargs={"prompt": custom_prompt}
                )
            except BaseException as e:
                print(f"Warning: Could not initialize OpenAI Chat model ({e}). Using FreeSmartContextChain.")

    # 3. Free Local FAISS Smart Retrieval Engine (Fallback)
    return FreeSmartContextChain(vector_store=vector_store, k=4)
