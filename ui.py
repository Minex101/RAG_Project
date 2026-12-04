import streamlit as st

from app.agent import ask_agent
from app.config import TICKERS

st.set_page_config(page_title="SEC-10K Filings Research Assistant", page_icon="📈")

st.title("📈 SEC-10K Filings Research Assistant")
st.caption("Answers from the latest 10-K filings")

# Optional: if empty, the router finds companies named in the question
tickers = st.multiselect(
    "Companies (optional)",
    TICKERS,
    max_selections=3,
    help="Leave empty to let the assistant find companies named in your question.",
)

question = st.text_input("Ask a question", placeholder="What legal proceedings is Apple involved in?")

if st.button("Ask") and question:
    with st.spinner("Searching the filing..."):
        result = ask_agent(question, tickers)

    st.markdown(result["answer"])
    st.caption(f"Source: {result['source_used']}")

    # Show what the answer was based on
    if result["source_used"] == "private_kb":
        with st.expander(f"Filing excerpts used ({len(result['kb_docs'])})"):
            for doc in result["kb_docs"]:
                st.markdown(f"**{doc.metadata['ticker']} 10-K, {doc.metadata['section']} "
                            f"({doc.metadata['section_name']})**")
                st.text(doc.page_content[:500] + "...")

    elif result["source_used"] == "web_search":
        with st.expander("Web results used"):
            st.text(result["web_results"])
