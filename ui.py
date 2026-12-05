import streamlit as st

from app.agent import ask_agent
from app.config import TICKERS

st.set_page_config(page_title="10-K Research", layout="centered")

# Layout and small text styles; colours are in .streamlit/config.toml
st.markdown("""
<style>
    .block-container { max-width: 760px; padding-top: 4.5rem; padding-bottom: 4rem; }
    header[data-testid="stHeader"] { background: transparent; }

    .eyebrow { color: #8A919C; font-size: 0.75rem; letter-spacing: 0.12em; text-transform: uppercase; margin: 0; }
    .title { font-size: 2.2rem; font-weight: 600; line-height: 1.2; margin: 0.3rem 0 0.5rem 0; color: #F2F3F5; }
    .subtitle { color: #8A919C; margin: 0 0 1rem 0; }
    .chip { display: inline-block; border: 1px solid #262A31; border-radius: 999px;
            padding: 0.15rem 0.65rem; margin-right: 0.35rem; font-size: 0.8rem; color: #C5CAD1; }

    .st-key-answer { background: #15181D; padding: 1.25rem 1.4rem; }
    .badge { display: inline-block; font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase;
             padding: 0.15rem 0.55rem; border-radius: 4px; margin-bottom: 0.6rem; }
    .badge-filing { background: rgba(46, 166, 122, 0.15); color: #4FC79A; }
    .badge-web { background: rgba(230, 170, 60, 0.15); color: #E8B455; }
    .badge-info { background: rgba(138, 145, 156, 0.15); color: #A9B0BA; }
    .note { color: #8A919C; font-size: 0.85rem; margin-top: 0.75rem; }
</style>
""", unsafe_allow_html=True)

# Header
chips = "".join(f'<span class="chip">{t}</span>' for t in TICKERS)
st.markdown(f"""
<p class="eyebrow">SEC 10-K Research</p>
<div class="title">Ask the filings</div>
<p class="subtitle">Answers with citations from the latest annual reports on SEC EDGAR.</p>
<div>{chips}</div>
""", unsafe_allow_html=True)

st.write("")

# Question form: Enter or the button submits
with st.form("ask", border=False):
    col_q, col_btn = st.columns([5, 1], vertical_alignment="bottom")
    with col_q:
        question = st.text_input(
            "Question",
            placeholder="How did Apple's gross margin change last year?",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

    # if empty, the router finds companies named in the question
    tickers = st.multiselect(
        "Companies",
        TICKERS,
        max_selections=3,
        placeholder="Companies (optional, otherwise taken from the question)",
        label_visibility="collapsed",
    )

# Badge shown above the answer, based on where it came from
BADGES = {
    "private_kb": ("badge-filing", "10-K filing"),
    "web_search": ("badge-web", "Web search · verify"),
    "insufficient_evidence": ("badge-info", "Not enough evidence"),
    "not_covered": ("badge-info", "Not covered"),
    "clarify": ("badge-info", "Need a company"),
}

if submitted and question:
    with st.spinner("Searching the filings..."):
        result = ask_agent(question, tickers)

    source = result["source_used"]

    with st.container(border=True, key="answer"):
        if source in BADGES:
            css_class, text = BADGES[source]
            st.markdown(f'<span class="badge {css_class}">{text}</span>', unsafe_allow_html=True)
        st.markdown(result["answer"])

    # Show what the answer was based on
    if source == "private_kb":
        with st.expander(f"Filing excerpts used ({len(result['kb_docs'])})"):
            for doc in result["kb_docs"]:
                st.markdown(f"**{doc.metadata['ticker']} · {doc.metadata['section']}** "
                            f"{doc.metadata['section_name']}")
                st.caption(doc.page_content[:500] + "...")

    elif source == "web_search":
        with st.expander("Web results used"):
            st.text(result["web_results"])
