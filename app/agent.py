from datetime import date
from typing import List, Literal, TypedDict
from pydantic import BaseModel, Field
from langchain_core.documents import Document 
from langgraph.graph import StateGraph, START, END

from app.components import llm, get_retriever, web_search
from app.config import TICKERS

# --


Section = Literal["Item 1", "Item 1A", "Item 1C", "Item 2", "Item 3",
                  "Item 5", "Item 7", "Item 7A", "Item 8", "any"]

MAX_SECTIONS = 3

class RouteDecision(BaseModel):
    route: Literal["kb", "direct"] = Field(
        description="Use kb for company or SEC filing questions; direct for greeting/simple chat."
        )
    sections: List[Section] = ["any"]   # 1 to 3 sections to search
    tickers: List[str] = []

class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"] = Field(
        description="good means evidence can answer the question; weak means not enough evidence to answer the question."
        )

class AgentState(TypedDict):
    question: str
    current_query: str
    kb_docs: List[Document]
    tickers: List[str]
    web_results: str
    kb_grade: str
    web_grade: str
    answer: str
    source_used: str
    retry_count: int
    sections: List[str]
    

# -- Nodes --
# -- NODE 1: Route Question --
router_llm = llm.with_structured_output(RouteDecision, method="json_mode")

def route_question(state: AgentState):
    question = state["question"]
    decision = router_llm.invoke(f'''
        You are a routing LLM. 
        Route to "kb" if the question is about a company's business, products, segments,
        risk factors, competition, results, revenue, margins, outlook or anything in its SEC 10-K filing.
        Route to "direct" only for greetings or simple chat.

        Also choose the sections to search. Usually pick one.
        Pick 2 or 3 only when the question needs different kinds of information,
        e.g. figures (Item 8) and the reasons behind them (Item 7), or a risk (Item 1A)
        and what actually happened (Item 7).
        - "Item 1": business, products, services, competitors
        - "Item 1A": risk factors, including any question about risks, threats or how something could hurt the company
        - "Item 1C": cybersecurity
        - "Item 2": properties
        - "Item 3": lawsuits and legal proceedings
        - "Item 5": dividends, buybacks, stock
        - "Item 7": why results changed, segment and product sales, outlook
        - "Item 8": exact figures such as total revenue, net income, EPS, cash, debt, assets, cash flow
        - "Item 7A": interest rate and currency risk
        - "any": unclear, or covers more than 3 sections (use it alone)

        Also list the stock tickers of every company the question names, including
        companies not in this list: {", ".join(TICKERS)}.
        Always use tickers (e.g. AAPL, AMD, TSLA), not company names.
        Use an empty list if no company is named.

        Question: {question}

        Return your response as valid JSON.
        Example:
        {{
            "route": "kb",
            "sections": ["Item 8", "Item 7"],
            "tickers": ["AAPL"]
        }}
    ''')

    # Clean up the sections: no duplicates, at most 3, and "any" only on its own
    sections = list(dict.fromkeys(decision.sections))[:MAX_SECTIONS]
    if not sections or "any" in sections:
        sections = ["any"]

    not_covered = [t.upper() for t in decision.tickers if t.upper() not in TICKERS]
    if not_covered:
        return {
            "answer": f"I don't cover {', '.join(not_covered)}. I only have 10-K filings for {', '.join(TICKERS)}.",
            "source_used": "not_covered",
        }
    
    # Companies named in the question win; the UI picker is only used when none are named
    named = [t.upper() for t in decision.tickers if t.upper() in TICKERS]
    tickers = named or state["tickers"]

    print("[ROUTER]", decision.route, sections, tickers, "\n")

    return {
        "current_query": question,
        "source_used": decision.route,
        "sections": sections,
        "tickers": tickers
    }

def route_after_router(state: AgentState) -> Literal["retrieve_kb", "ask_which_company", "direct_answer", "end"]:
    if state["source_used"] == "not_covered":
        return "end"
    if state["source_used"] != "kb":
        return "direct_answer"
    if not state["tickers"]:
        return "ask_which_company"
    return "retrieve_kb"

# -- NODE 2: Retrieve from KB Docs --

def retrieve_kb(state: AgentState):
    query = state["current_query"]
    sections = state["sections"] if state["retry_count"] == 0 else ["any"]

    # Keep about 8 chunks in total, split across every company x section search
    searches = len(state["tickers"]) * len(sections)
    k = max(1, 8 // searches)

    docs = []
    for ticker in state["tickers"]:
        for section in sections:
            docs += get_retriever(ticker=ticker, section=section, k=k).invoke(query)

    print("[KB Retriever] Tickers:", state["tickers"])
    print("[KB Retriever] Sections:", sections, f"(k={k} each)")

    print("[KB Retriever] Query:", query)
    print(f"[KB Retriever] Retrieved: {len(docs)} chunks\n")

    return {"kb_docs": docs}

# -- NODE 3: Grade KB Evidence --

kb_grade_llm = llm.with_structured_output(EvidenceGrade, method="json_mode")

def grade_kb_evidence(state: AgentState):
    question = state["question"]

    context = "\n\n".join(
        f"[{doc.metadata.get('ticker')} {doc.metadata.get('form')} | "
        f"{doc.metadata.get('section')} {doc.metadata.get('section_name')} | "
        f"filed {doc.metadata.get('filing_date')}]\n{doc.page_content}"
        for doc in state["kb_docs"]
    )

    grade = kb_grade_llm.invoke(f'''
        You are an evidence grading LLM.
        Grade "good" if the excerpts contain every fact needed to answer the question.
        A number counts as present if it is stated, or can be calculated from figures
        in the excerpts (growth rates, shares, margins).

        Grade "weak" if any part of the question cannot be answered from the excerpts.
        
        Question: 
        {question}

        Private KB Evidence:
        {context}

        Can the evidence answer the question? Grade as "good" if it can answer.
        return "weak" if it cannot answer or is incomplete.

        return your response as valid JSON.

        Example:
        {{"grade": "good"}}
    ''')

    print("[KB Grader] Grade:", grade.grade, "\n")

    return {"kb_grade": grade.grade}

def decide_after_kb_grader(state: AgentState) -> Literal["generate_from_kb", "widen_search", "search_web"]:
    if state["kb_grade"] == "good":
        return "generate_from_kb"
    if state["sections"] != ["any"]: # try searching all the sections
        return "widen_search"
    return "search_web"

# -- NODE 4: Widen Search --
def widen_search(state: AgentState):
    print("[Widen Search] Sections", state["sections"], "were weak, searching all sections\n")
    return {"sections": ["any"]}

# -- NODE 5: Tavily Web Search --

def search_web(state: AgentState):
    query = state["current_query"]

    print("[Tavily Search] Query:", query)

    result = web_search.invoke({"query": query})

    if isinstance(result, dict):
        answer = result.get("answer", "")
        results = result.get("results", [])
        lines = []
        if answer:
            lines.append(f"Tavily answer: {answer}")

        for item in results:
            title = item.get("title", "")
            url = item.get("url", "")
            content = item.get("content", "")
            lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")

        web_text = "\n\n".join(lines) if lines else str(result)

    else:
        web_text = str(result)

    print("[Tavily Search] Result characters:", len(web_text), "\n")

    return {
        "web_results" : web_text,
        "source_used" : "web",
    }

# -- NODE 6: Grade Web Retrieved Evidence --
web_grader_llm = llm.with_structured_output(EvidenceGrade, method="json_mode")

def grade_web_evidence(state: AgentState):
    question = state["question"]
    web_results = state["web_results"]

    grade = web_grader_llm.invoke(f'''
    You are an evidence grader
    Today's date is {date.today()}.

    Question:
    {question}

    Web search evidence:
    {web_results}

    Can this web evidence answer the question?
    Return "good" if it can answer.
    Return "weak" if it cannot answer or is incomplete.
    Also return "weak" if:
    - The figures are for a different year or period than the question asks about.
    - It is forecasts, predictions or opinions rather than reported facts.
    - You cannot tell which year or period the figures are for.
    - The question asks about the present or the latest year, but the evidence is only about events more than 2 years old.

    Return your answer as a valid JSON.

    Example: 
    {{"grade": "good"}}
    ''')

    print("[Web Grader]", grade.grade, "\n")

    return {"web_grade": grade.grade}

MAX_RETRIES = 1

def decide_after_web_grade(state: AgentState) -> Literal["generate_from_web", "rewrite_query", "answer_insufficient"]:
    if state["web_grade"] == "good":
        return "generate_from_web"

    if state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"

    return "answer_insufficient"

# -- NODE 7: Rewrite the Query --

def rewrite_query(state: AgentState):
    question = state["question"]
    retry_count = state["retry_count"] + 1

    rewritten = llm.invoke(f'''
    Rewrite the question for better retrieval and web search.

    Rules:
    - Preserve the original intent
    - Make it specific and search friendly
    - Do not answer
    - Return only the rewritten query

    Original question:
    {question}
    ''').content.strip()

    print("[Rewriter]", rewritten, "\n")

    return {
        "current_query": rewritten,
        "retry_count": retry_count
    }

# -- NODE 8: Generate from private KB --

def generate_from_kb(state: AgentState):
    question = state["question"]

    context = "\n\n".join(
        f"[{doc.metadata.get('ticker')} {doc.metadata.get('form')} | "
        f"{doc.metadata.get('section')} {doc.metadata.get('section_name')} | "
        f"filed {doc.metadata.get('filing_date')}]\n{doc.page_content}"
        for doc in state["kb_docs"]
    )

    answer = llm.invoke(f'''
    You are an equity research assistant.
    Answer using ONLY the SEC filing excerpts below.

    Rules:
    - Do not invent facts or numbers. Only quote numbers that appear in the excerpts.
    - Cite each claim using the ticker and section in the excerpt header, e.g. (TICKER 10-K, Item 1A).
    - If the excerpts only partly answer, say what is missing.
    - Do not give buy/sell/hold advice.
    - Write numbers exactly as shown in the excerpts, with their units (e.g. in millions).
    - Check the year heading before using a number from a table.

    Question:
    {question}

    Private KB context:
    {context}
    ''').content

    return {
        "answer": answer,
        "source_used": "private_kb"
    }

# -- NODE 9: Generate from Web Search --

def generate_from_web(state: AgentState):
    question = state["question"]
    web_context = state["web_results"]

    answer = llm.invoke(f'''
        You are an equity research assistant.
        The SEC filing excerpts were insufficient, so web search was used.

        Rules:
        - Start by saying this answer comes from web search, not the SEC filing.
        - Mention that web search is less reliable than the SEC filing, and that the user should verify the information.
        - Answer using ONLY the web search results below.
        - Use ONLY the context below. Do not invent facts or numbers.
        - Include the URL for each claim.
        - Do not give buy/sell/hold advice.
        - State the year or period for every number. If a source does not say which period a number is for, do not use it.
        - Do not mix up quarterly and full-year figures. Only call a number "fiscal year" if the source says it is for the full year.
        - Ignore forecasts, predictions and analyst estimates. Only use reported facts.
        - If sources disagree, say so and give both with their URLs.

        Question:
        {question}

        Context:
        {web_context}
    ''').content

    return {
        "answer": answer,
        "source_used": "web_search" 
    }

# -- NODE 10: Direct Answer

def direct_answer(state: AgentState):
    question = state["question"]

    answer = llm.invoke(f'''
    Respond briefly and naturally
    Do not give buy/sell/hold advice or state company facts or numbers.

    Prompt back to user and mention that your an Agentic AI designed for SEC-10K research. Direct the user back to this topic.
    Do this only when the user is going off track, stick to the purpose.

    Message:
    {question}
    ''').content

    return {
        "answer": answer,
        "source_used": "direct"
    }

def ask_which_company(state: AgentState):
    return {
        "answer": f"Which company do you mean? I have: {', '.join(TICKERS)}.",
        "source_used": "clarify",
    }

# -- NODE 11: Insufficient Evidence answer --

def answer_insufficient(state: AgentState):
    answer = (
        "I could not find enough reliable evidence in the private knowledge base "
        "or the web search results to answer this confidently. "
        "Please provide more specific documents or rephrase the question."
    )

    return {
        "answer": answer,
        "source_used": "insufficient_evidence"
    }

# -- LANGGRAPH WORKFLOW --

workflow = StateGraph(AgentState)

workflow.add_node("route_question", route_question)
workflow.add_node("retrieve_kb", retrieve_kb)
workflow.add_node("grade_kb_evidence", grade_kb_evidence)
workflow.add_node("widen_search", widen_search)
workflow.add_node("search_web", search_web)
workflow.add_node("grade_web_evidence", grade_web_evidence)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate_from_kb", generate_from_kb)
workflow.add_node("generate_from_web", generate_from_web)
workflow.add_node("direct_answer", direct_answer)
workflow.add_node("answer_insufficient", answer_insufficient)

workflow.add_edge(START, "route_question")

workflow.add_conditional_edges(
    "route_question",
    route_after_router,
    {
        "retrieve_kb": "retrieve_kb",
        "ask_which_company": "ask_which_company",
        "direct_answer": "direct_answer",
        "end": END,
    },
)

workflow.add_edge("retrieve_kb", "grade_kb_evidence")

workflow.add_conditional_edges(
    "grade_kb_evidence",
    decide_after_kb_grader,
    {
        "generate_from_kb": "generate_from_kb",
        "widen_search": "widen_search",
        "search_web": "search_web",
    },
)

workflow.add_edge("search_web", "grade_web_evidence")

workflow.add_conditional_edges(
    "grade_web_evidence",
    decide_after_web_grade,
    {
        "generate_from_web": "generate_from_web",
        "rewrite_query": "rewrite_query",
        "answer_insufficient": "answer_insufficient",
    },
)

workflow.add_node("ask_which_company", ask_which_company)

workflow.add_edge("rewrite_query", "retrieve_kb")
workflow.add_edge("widen_search", "retrieve_kb")
workflow.add_edge("generate_from_kb", END)
workflow.add_edge("generate_from_web", END)
workflow.add_edge("direct_answer", END)
workflow.add_edge("ask_which_company", END)
workflow.add_edge("answer_insufficient", END)

app = workflow.compile()

# -- RUN --

def ask_agent(question: str, tickers: list[str] | None = None):
    initial_state = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "sections": ["any"],
        "tickers": tickers or [],
    }

    result = app.invoke(initial_state)

    print("\nSOURCE USED:", result["source_used"])
    print("\nANSWER:\n", result["answer"])
    return result


if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'exit'): ")
        if q.lower() == "exit":
            break
        ask_agent(q)