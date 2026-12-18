"""PitchPilot - multi-agent startup idea validator.   Run: streamlit run app.py"""
import streamlit as st
from agents.rag import Index
from agents import pipeline, llm, tools

st.set_page_config(page_title="PitchPilot", page_icon="🚀", layout="wide")


@st.cache_resource
def idx():
    return Index("data")


st.title("🚀 PitchPilot - AI Startup Idea Validator")
st.caption("LangGraph: Planner → LangChain Tools → Researcher (LangChain Retriever) → Critic → Writer → Reviewer  |  "
           + ("🟢 LLM connected" if llm.available() else "🟡 Offline mode (no API key needed)"))

with st.sidebar:
    st.header("Your idea")
    name = st.text_input("Startup name", "StudyBuddy")
    idea = st.text_area("Describe it (problem, who, why better)", height=150, value=(
        "Students struggle to revise before exams and waste time on scattered notes. "
        "An AI app that turns class notes into personalized daily revision plans and quizzes, "
        "unlike generic note apps."))
    st.subheader("Assumptions (tools use these)")
    users = st.number_input("Total target users", 1000, 100_000_000, 2_000_000, step=100_000)
    reach = st.slider("Reachable % (SAM)", 1, 100, 20)
    price = st.number_input("Price per month (Rs)", 0, 5000, 99)
    churn = st.slider("Monthly churn %", 1, 50, 8)
    cac = st.number_input("Customer acquisition cost (Rs)", 1, 10000, 250)
    hitl = st.toggle("Human-in-the-loop: let me edit before final", True)
    go = st.button("Validate idea", type="primary", use_container_width=True)

if go:
    s = pipeline.run(name, idea, dict(users=users, reach=reach, price=price, churn=churn, cac=cac), idx())
    st.session_state["res"] = s

s = st.session_state.get("res")
if not s:
    st.info("Fill the sidebar and click **Validate idea**.")
    st.stop()

c = s["crit"]
a, b, d = st.columns(3)
a.metric("Idea score", f"{c['total']}/100")
b.metric("Verdict", c["verdict"].split(" - ")[0])
d.metric("LTV / CAC", s["econ"]["LTV_CAC"])
st.progress(c["total"] / 100)

t1, t2, t3, t4 = st.tabs(["📄 Pitch", "🧮 Critic scorecard", "🔍 Agent trace", "✅ Evaluation"])
with t1:
    st.subheader(c["verdict"])
    for sec, txt in s["pitch"].items():
        if hitl:
            s["pitch"][sec] = st.text_area(sec, txt, height=90 if sec not in ("Risks", "30-day plan") else 120, key=f"ed_{sec}")
        else:
            st.markdown(f"**{sec}**\n\n{txt}")
    md = "\n\n".join(f"## {k}\n{v}" for k, v in s["pitch"].items())
    st.download_button("⬇ Download pitch (.md)", f"# {s['name']}\n\n{md}", file_name=f"{s['name']}_pitch.md")
with t2:
    st.bar_chart(c["scores"])
    for k, v in c["scores"].items():
        st.write(f"**{k}**: {v}/20 — {c['why'][k]}")
    st.warning(f"Fix first: {c['weakest']}")
with t3:
    st.code("\n".join(s["trace"]), language="text")
    st.write("**Retrieved knowledge**")
    for ch in s["tips"]:
        st.caption(f"{ch['source']} • {ch['score']}")
        st.text(ch["text"])
with t4:
    x, y = st.columns(2)
    x.metric("Pitch completeness", s["completeness"])
    y.metric("Advice grounded in knowledge base", s["grounded"])
    st.caption("Completeness = required sections present. Groundedness = share of risk/plan lines traceable to retrieved documents (anti-hallucination check).")
