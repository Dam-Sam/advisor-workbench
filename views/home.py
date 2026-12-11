import streamlit as st

from workbench import ai
from workbench.ui import get_book_drift, get_dataset, get_recon, money, seed, sidebar


ds = get_dataset(seed())
rec = get_recon(seed())
sidebar(ds)
drift = get_book_drift(seed())

st.title("Advisor Portfolio Workbench")
st.markdown(
    "A working prototype of the tools an investment analytics team builds for portfolio managers and "
    "advisors: **a book-wide portfolio view**, **an automated daily trade and position reconciliation**, "
    "and **AI drafting with guardrails**. Built by Sam Zhang."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Assets in the demo book", money(drift.market_value.sum()))
c2.metric("Accounts outside target band", f"{int(drift.needs_rebalance.sum())} of {len(drift)}")
c3.metric("Open reconciliation breaks", rec.summary["open_breaks"], help="Trade, position and cash breaks")
c4.metric("AI mode", "Live model" if ai.live_available() else "Templates",
          help="Templates are used when no API key is configured")

st.divider()
a, b, c = st.columns(3)
with a:
    st.subheader("1 · Portfolio")
    st.write("Every account's look-through allocation against its model, drift flags, then a drill-down: "
             "performance vs. a 60/40 benchmark, volatility, drawdown and each holding's share of risk.")
    st.page_link("views/portfolio.py", label="Open portfolio view", icon="📈")
with b:
    st.subheader("2 · Reconciliation")
    st.write("Matches our book against the custodian's trade, position and dividend files in SQL. "
             "Breaks land in one queue with impact, age and severity; position breaks are traced to causes.")
    st.page_link("views/reconciliation.py", label="Open reconciliation", icon="🔁")
with c:
    st.subheader("3 · AI assistant")
    st.write("Drafts break explanations and client update notes. Python computes every number; outputs are "
             "checked for ungrounded figures and advice language, approved by a human, and logged.")
    st.page_link("views/ai_assistant.py", label="Open AI assistant", icon="🤖")

st.caption("Synthetic accounts and custodian files; not investment advice. Source on GitHub.")
