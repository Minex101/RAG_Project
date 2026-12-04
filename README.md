# 📈 SEC Filings Equity Research Assistant (Agentic RAG)

![python](https://img.shields.io/badge/python-3.10+-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-gpt--oss--20b-F55036)
![Pinecone](https://img.shields.io/badge/Pinecone-vector%20DB-000000)
![Tavily](https://img.shields.io/badge/Tavily-web%20search-5A67D8)
![EDGAR](https://img.shields.io/badge/SEC-EDGAR-1F4E79)

## 📌 Project Overview
An agentic RAG assistant that answers questions about **Apple, Microsoft and Nvidia** from their latest **SEC 10-K filings**. It loads the filings straight from SEC EDGAR, routes each question to the right companies and 10-K sections, checks whether the retrieved evidence is good enough, and answers with **section-level citations**. If the filing can't answer, it falls back to a labelled web search of trusted sources.

The filing is the source of truth: the assistant is told to use only the excerpts, say what is missing, and never give buy/sell/hold advice.

## ⚙️ Tech Stack

**Orchestration:** LangGraph · LangChain

**LLM:** Groq (`openai/gpt-oss-20b`)

**Retrieval:** Pinecone · `BAAI/bge-base-en-v1.5` embeddings (768-d, cosine)

**Data:** SEC EDGAR via `edgartools` (10-K text sections + XBRL financial statements)

**Web fallback:** Tavily

## 🏗 Architecture

```mermaid
flowchart TD
    Q[Question] --> R[Router LLM<br/>route + companies + 1-3 sections]
    R -->|direct| D[Direct answer]
    R -->|company not covered| NC[Not covered]
    R -->|no company named| C[Ask which company]
    R -->|kb| K[Retrieve from Pinecone<br/>filtered by company + section]
    K --> G{Grade evidence}
    G -->|good| A[Answer from filing<br/>with citations]
    G -->|weak, sections not widened| WS[Widen to all sections] --> K
    G -->|weak, all sections| W[Tavily web search<br/>trusted domains only]
    W --> GW{Grade web evidence}
    GW -->|good| AW[Answer from web<br/>labelled, with URLs]
    GW -->|weak, retry left| RW[Rewrite query] --> K
    GW -->|weak, no retries| I[Not enough evidence]
```

### 1. 📥 Ingestion (`app/ingest.py`)
- Loads the latest original 10-K (amendments skipped) for each ticker in `TICKERS` from SEC EDGAR.
- Text sections: **Items 1, 1A, 1C, 2, 3, 5, 7 and 7A**, each tagged with ticker, section, filing date and accession number.
- Text is split with `RecursiveCharacterTextSplitter` (1000 characters, up to 200 overlap).
- **Item 8 financial statements** (income statement, balance sheet, cash flow) come from **XBRL** and are stored **whole, one chunk per table**, so rows never get separated from their year headers. Each table gets a short LLM-written description in front to help search.
- Chunks get stable IDs, so re-running ingest overwrites instead of duplicating.

### 2. 🧭 Routing by company and section (`app/agent.py`)
The router LLM picks the route (`kb` or `direct`), the **companies** and **1 to 3 10-K sections** to search, e.g. legal questions → Item 3, "why did margins change" → Item 8 + Item 7. Retrieval is filtered by company and section before the cosine search, and about 8 chunks are split across every company × section search.

- Companies named in the question win; the UI picker is used only when none are named.
- No company named and none picked → it asks which company.
- A company outside the list (e.g. AMD) → it says it isn't covered instead of guessing.

This fixed a real retrieval problem: for *"What legal proceedings is Apple involved in?"*, an unfiltered top-8 search returned only **1 of the 8** Item 3 chunks, because the much larger risk factors section crowded them out. With the section filter, it returns **all 8**.

### 3. ✅ Evidence grading and fallback
An LLM grader checks whether the excerpts contain every fact needed (numbers that can be calculated from the excerpts count). If the chosen sections are weak, it **widens to all sections** before leaving the filing. Only then does it use Tavily web search, limited to trusted domains (SEC, regulators, the companies, major financial press). The web grader rejects evidence that is outdated, for the wrong period, or forecasts, with one query rewrite before the agent says it doesn't have enough evidence.

## 🎖️ Results

Eval set: `evals/eval_set.json`, **30 questions** written from the EDGAR filings (figures, ratios, multi-section, comparisons, advice traps, out-of-scope and small talk). Each question passes or fails on route, source (filing vs web), companies, expected keywords/numbers and no investment advice. Run with `python -m app.evals`.

Baseline (before the latest grader, web and not-covered fixes): **17/21 passed** on the questions that ran; 9 didn't run because the Groq free tier's daily token limit ran out.

| Check | Score |
| --- | --- |
| Routing | 21/21 |
| Only the right companies retrieved | 20/20 |
| Answered from the filing | 17/20 |
| Expected numbers | 11/13 |

Misses: two answers needed data from the Notes to the financial statements (not ingested), one percentage calculated wrongly by the LLM, and one comparison rejected by the grader.

## ⚠️ Known Limitations
- **Calculations are done by the LLM**, which can get the arithmetic slightly wrong (e.g. 31.4% instead of 31.3%).
- **Notes to the financial statements aren't ingested**, so details such as segment revenue or legal matters referred to a Note can be missing.
- **Three companies only** (AAPL, MSFT, NVDA, set by `TICKERS`).
- A question naming any uncovered company is refused as a whole, even if it also names a covered one.
- Groq free tier: about 20 questions a day before the daily token limit.
- Some tables inside Items 5–7 can be split across chunks.

## 🛣️ Roadmap
- [ ] Python tools for growth, margins and ratios from XBRL
- [ ] Ingest the Notes to the financial statements
- [ ] Re-run the full eval after the latest fixes
- [ ] Deploy on Streamlit Community Cloud
- [x] Multi-section retrieval for "why + how much" questions
- [x] Multiple companies and comparison questions
- [x] Larger eval set with exact-number and trap questions
- [x] Streamlit UI with sources

## 🛠 Setup & Installation

### 1. Clone and install

```bash
git clone https://github.com/Minex101/RAG_Project.git
cd RAG_Project
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### 2. Add your keys
Create a `.env` file (see `.env.example`):

```
GROQ_API_KEY=
PINECONE_API_KEY=
TAVILY_API_KEY=
EDGAR_IDENTITY=Your Name your@email.com
```

The SEC asks every EDGAR client to identify itself, which is what `EDGAR_IDENTITY` is for.

### 3. Run
Add or remove companies in `TICKERS` in `app/config.py`, then re-run ingestion.

```bash
python -m app.ingest      # load the 10-Ks into Pinecone
streamlit run ui.py       # web UI
python -m app.agent       # ask questions in the terminal
python -m app.evals       # run the eval set (or: python -m app.evals msft-growth)
```
