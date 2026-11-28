import time
import os

from edgar import Company
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore


from app.components import llm
from app.config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, INDEX_NAME, TICKERS, NAMESPACE

# ---


# Split the documents into chunks for processing
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    add_start_index=True
)

# Create embedding model for the chunks
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    encode_kwargs={"normalize_embeddings": True},  # unit-length vectors for cosine similarity
)

# Create the Pinnecone vector store from the chunks and embeddings
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# Create the index if it doesn't exist
existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]
if INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=INDEX_NAME,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    
while not pc.describe_index(INDEX_NAME).status["ready"]:
    time.sleep(2)

print("\n-- PINECONE VECTOR STORE --")
print("Pinecone index ready:", INDEX_NAME)

def get_filings(ticker):
    """ Get the SEC-10K filings for the ticker from EDGAR """
    company = Company(ticker)
    filings = company.get_filings(form="10-K", amendments=False).latest()

    if filings is None:
        raise ValueError(f"Error: No SEC-10K found for {ticker}.")
    
    tenk = filings.obj()

    print("\n-- SEC-10K FILING --")
    print(filings)

    return filings, tenk

def chunk_sections(ticker, filings, tenk):
    """ Convert the sections into chunks """

    # Sections we want from the 10-K
    sections = [
        ("Item 1", "Business", tenk.business),
        ("Item 1A", "Risk Factors", tenk.risk_factors),
        ("Item 1C", "Cybersecurity", tenk["Item 1C"]),
        ("Item 2", "Properties", tenk["Item 2"]),
        ("Item 3", "Legal Proceedings", tenk["Item 3"]),
        ("Item 5", "Market for Stock, Dividends and Buybacks", tenk["Item 5"]),
        ("Item 7", "MD&A", tenk.management_discussion),
        ("Item 7A", "Market Risk", tenk["Item 7A"]),
    ]

    # One Document per section, with metadata for filtering and citations
    raw_documents = []
    for item, name, text in sections:
        if not text:
            print(f"Skipped {item} ({name}): no text found")
            continue
            
        raw_documents.append(
            Document(
                page_content=text,
                metadata={
                    "ticker": ticker,
                    "form": "10-K",
                    "section": item,
                    "section_name": name,
                    "filing_date": str(filings.filing_date),
                    "period": str(filings.period_of_report),
                    "accession_no": filings.accession_no,
                    "url": filings.homepage_url,
                    },
                )
            )

    print("\n-- SECTIONS --")
    print(f"Sections loaded: {len(raw_documents) / len(sections)}")

    # Split into chunks
    chunks = splitter.split_documents(raw_documents)
    return chunks

def chunk_tables(ticker, filings, tenk):
    """ One chunk per table and description of the table. """

    financials = tenk.financials # Get the SEC-10K XBRL table data
    if not financials:
        print("Skipped Item 8: no financial data found")
        return []

    statements = [
        ("Income Statement", financials.income_statement()),
        ("Balance Sheet", financials.balance_sheet()),
        ("Cash Flow Statement", financials.cash_flow_statement()),
    ]

    print("\n-- TABLES --")
    table_chunks = []
    for i, (name, statement) in enumerate(statements):
        if statement is None:
            print(f"Skipped {name}: not found")
            continue

        table = statement.to_markdown()

        description = llm.invoke(f'''
        Describe this {ticker} {name} in 3-4 sentences so it can be found by search.
        Say what it shows, which years, the units, and the main line items.
        Do not include any numbers except the years. Do not add outside facts.

        {table}
        ''').content

        print(f"{name}: {description}\n")

        table_chunks.append(
            Document(
                page_content=f"{description}\n\n{table}",
                metadata={
                    "ticker": ticker,
                    "form": "10-K",
                    "section": "Item 8",
                    "section_name": name,
                    "filing_date": str(filings.filing_date),
                    "period": str(filings.period_of_report),
                    "accession_no": filings.accession_no,
                    "url": filings.homepage_url,
                    "start_index": i,   # keeps the ids different
                    },
                )
            )

    print(f"Tables loaded: {len(table_chunks)}/{len(statements)}")
    return table_chunks

def upload_to_pinecone(chunks):
    """ Upload chunks to Pinecone. Stable ids mean re-running overwrites. """
    ids = [
        f"{c.metadata['ticker']}-{c.metadata['accession_no']}-{c.metadata['section']}-{c.metadata['start_index']}"
        for c in chunks
    ]

    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embedding_model,
        index_name=INDEX_NAME,
        namespace=NAMESPACE,
        ids=ids,
    )

    print("\n -- UPLOAD TO PINECONE --")
    print("Uploaded chunks:", len(chunks), "to namespace:", NAMESPACE)

def ingest_company(ticker):
    """ Complete master pipeline for each ticker"""
    filings, tenk = get_filings(ticker)
    chunks = chunk_sections(ticker, filings, tenk)
    chunks += chunk_tables(ticker, filings, tenk)

    upload_to_pinecone(chunks)
    print(f"{ticker}: uploaded {len(chunks)} chunks to {NAMESPACE}")


# ---

if __name__ == "__main__":
    for ticker in TICKERS:
        try:
            ingest_company(ticker)
        except Exception as e:
            print(f"⚠️ ERROR: Failed {ticker}: {e}")
        time.sleep(5) # To deal with rate limits