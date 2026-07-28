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
    and context extraction when no valid API key is provided.
    Guarantees 100% working PDF QA out-of-the-box for free!
    """

    def __init__(self, vector_store: Any, k: int = 4, warning_msg: Optional[str] = None):
        self.vector_store = vector_store
        self.k = k
        self.warning_msg = warning_msg

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        question = inputs.get("question", "")
        if not question:
            return {
                "answer": "Please ask a valid question about your uploaded PDF documents.",
                "source_documents": [],
                "warning": self.warning_msg
            }

        docs = self.vector_store.similarity_search(question, k=self.k)
        if not docs:
            return {
                "answer": "No relevant content found in the uploaded PDF documents for this query.",
                "source_documents": [],
                "warning": self.warning_msg
            }

        formatted_sources = []
        context_snippets = []
        for i, doc in enumerate(docs, start=1):
            text = doc.page_content.strip()
            context_snippets.append(text)
            formatted_sources.append(doc)

        combined_context = "\n\n---\n\n".join(context_snippets[:3])

        note_prefix = f"*(Note: {self.warning_msg})*\n\n" if self.warning_msg else ""
        answer = (
            f"**Information retrieved from uploaded PDF document(s):**\n\n"
            f"{combined_context}\n\n"
            f"{note_prefix}"
            f"*(Powered by local FAISS semantic similarity search with HuggingFace `all-MiniLM-L6-v2`).* "
        )

        return {
            "answer": answer,
            "source_documents": formatted_sources,
            "warning": self.warning_msg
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
    Surfaces explicit status warning messages if API initialization fails.
    """
    g_key = (google_api_key or os.getenv("GOOGLE_API_KEY") or "").strip()
    o_key = (openai_api_key or os.getenv("OPENAI_API_KEY") or "").strip()
    warning_msg = None

    # 1. Google Gemini API Engine
    if provider == "google" or (provider != "openai" and g_key):
        if ChatGoogleGenerativeAI is None:
            warning_msg = "Google GenAI package (langchain-google-genai) is not installed."
        elif not g_key:
            warning_msg = "No Google Gemini API Key provided. Using free FAISS search."
        elif "your-google-api-key" in g_key.lower() or len(g_key) < 10:
            warning_msg = "Invalid Google Gemini API Key format. Using free FAISS search."
        else:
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

                chain = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=retriever,
                    memory=memory,
                    return_source_documents=True,
                    combine_docs_chain_kwargs={"prompt": custom_prompt}
                )
                chain.warning_msg = None
                return chain
            except (ValueError, KeyError, AttributeError, Exception) as e:
                warning_msg = f"Could not initialize Google Gemini model ({str(e)}). Using free FAISS search."

    # 2. OpenAI GPT Engine
    if provider == "openai" or (provider != "google" and o_key):
        if ChatOpenAI is None:
            warning_msg = "LangChain OpenAI package is not installed."
        elif not o_key:
            warning_msg = "No OpenAI API Key provided. Using free FAISS search."
        elif not o_key.startswith("sk-") or "your-openai-api-key" in o_key.lower() or len(o_key) < 20:
            warning_msg = "Invalid OpenAI API Key format. Using free FAISS search."
        else:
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

                chain = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=retriever,
                    memory=memory,
                    return_source_documents=True,
                    combine_docs_chain_kwargs={"prompt": custom_prompt}
                )
                chain.warning_msg = None
                return chain
            except (ValueError, KeyError, AttributeError, Exception) as e:
                warning_msg = f"Could not initialize OpenAI Chat model ({str(e)}). Using free FAISS search."

    # 3. Free Local FAISS Smart Retrieval Engine (Fallback)
    return FreeSmartContextChain(vector_store=vector_store, k=4, warning_msg=warning_msg)
