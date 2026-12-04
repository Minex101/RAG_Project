import os

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

from app.config import EMBEDDING_MODEL, INDEX_NAME, NAMESPACE, LLM_MODEL, LLM_TEMPERATURE

# ---

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    encode_kwargs={"normalize_embeddings": True},
)

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# LLM (Groq)
llm = ChatGroq(
    model_name=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
    reasoning_effort="low",   # think less, so there is room to answer
    max_tokens=3000,          # limit for thinking + answer
    max_retries=5,
)

# ---

# Tavily Websearch
web_search = TavilySearch(
    max_results=5,
    topic = "general",
    include_answer = False,
    include_raw_content = False,
    include_domains = [           # only trusted sources
        "sec.gov", "justice.gov", "ftc.gov", "europa.eu",
        "apple.com", "microsoft.com", "nvidia.com",
        "reuters.com", "bloomberg.com", "cnbc.com", "ft.com", "wsj.com", "apnews.com",
    ]
)

print ("\n-- Tavily Websearch --")
print("Tavily Websearch configured:", bool(os.getenv("TAVILY_API_KEY")))

# ---

# PineCone Retriever
def get_retriever(ticker: str, section: str = "any", k: int = 8):

    vector_store = PineconeVectorStore(
        index=pc.Index(INDEX_NAME),
        embedding=embedding_model,
        namespace=NAMESPACE,
    )

    search_filter = {"ticker": ticker}          # only this company
    if section != "any":
        search_filter["section"] = section      # and only this section

    return vector_store.as_retriever(search_kwargs={"k": k, "filter": search_filter})