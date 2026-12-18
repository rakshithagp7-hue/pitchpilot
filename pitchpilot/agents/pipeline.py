"""Multi-agent workflow built with LangGraph (StateGraph) + LangChain (tools, retriever):
Planner -> Tools -> Researcher(RAG) -> Critic -> Writer -> Reviewer --(missing sections?)--> Writer ... -> END"""
import operator
from typing import Annotated, Any, TypedDict
from langgraph.graph import StateGraph, END
from . import tools, llm
from .rag import PlaybookRetriever
from .critic import critique
from .rag import tok

CATS = {
    "edtech": "student learn study exam course teach school college tutor education",
    "health": "health fitness doctor patient diet medical yoga sleep mental wellness",
    "fintech": "money pay loan bank invest budget expense saving finance insurance upi",
    "food": "food restaurant meal recipe delivery grocery cook kitchen",
    "mobility": "ride travel bus cab transport parking trip commute vehicle",
    "productivity": "task work team meeting calendar email notes workflow office",
}
SECTIONS = ["One-liner", "Problem", "Solution", "Market", "Business model", "Risks", "30-day plan"]


def planner(st):
    words = set(tok(st["idea"]))
    best = max(CATS, key=lambda c: len(words & set(tok(CATS[c]))))
    st["category"] = best if words & set(tok(CATS[best])) else "general"
    st["trace"].append(f"Planner: category = {st['category']}; plan = tools -> research -> critique -> write -> review")


def tool_step(st):
    i = st["inputs"]
    st["market"] = tools.market_size_tool.invoke({"total_users": i["users"], "reach_pct": i["reach"], "price_month": i["price"]})
    st["econ"] = tools.unit_economics_tool.invoke({"price_month": i["price"], "churn_pct": i["churn"], "cac": i["cac"]})
    st["trace"] += [f"Action: market_size -> {st['market']}", f"Action: unit_economics -> {st['econ']}"]


def researcher(st, index):
    docs = PlaybookRetriever(index=index, k=4).invoke(f"{st['category']} startup risks {st['idea']}")
    st["tips"] = [{"text": d.page_content, **d.metadata} for d in docs]
    st["trace"].append("Researcher: retrieved " + ", ".join(f"{c['source']}({c['score']})" for c in st["tips"]))


def critic(st):
    st["crit"] = critique(st["idea"], st["inputs"], st["market"], st["econ"])
    st["trace"].append(f"Critic: score {st['crit']['total']}/100, weakest = {st['crit']['weakest']}")


def _bullets(st, key):
    out = []
    for c in st["tips"]:
        for line in c["text"].split("\n")[1:]:
            if line.startswith("- ") and (key in c["text"].lower().split("\n")[0]):
                out.append(line)
    return out[:3]


def writer(st, skip=()):
    i, m, e, c = st["inputs"], st["market"], st["econ"], st["crit"]
    name = st["name"]
    risks = [l for ch in st["tips"] if "risk" in ch["text"].split("\n")[0].lower() or "fail" in ch["text"].split("\n")[0].lower()
             for l in ch["text"].split("\n")[1:] if l.startswith("- ")][:3] or ["- Validate demand with 10 real users before building."]
    plan = [l for ch in st["tips"] if "go-to-market" in ch["text"].lower() or "validation" in ch["text"].lower()
            for l in ch["text"].split("\n")[1:] if l.startswith("- ")][:4] or ["- Interview 10 target users."]
    P = {
        "One-liner": f"{name}: {st['idea'].split('.')[0].strip()}.",
        "Problem": f"Target users ({st['category']}) lose time and money on this today. Weakest signal in your pitch: {c['weakest']}.",
        "Solution": st["idea"],
        "Market": f"TAM {tools.inr(m['TAM'])}/yr, SAM {tools.inr(m['SAM'])}/yr, realistic SOM {tools.inr(m['SOM'])}/yr "
                  f"({i['users']:,} users x Rs {i['price']}/month, {i['reach']}% reachable).",
        "Business model": f"Subscription at Rs {i['price']}/month. LTV Rs {e['LTV']}, CAC Rs {e['CAC']}, LTV/CAC {e['LTV_CAC']}, "
                          f"payback {e['payback_months']} months, avg lifetime {e['lifetime_months']} months.",
        "Risks": "\n".join(risks),
        "30-day plan": "\n".join(plan),
    }
    st["pitch"] = {k: v for k, v in P.items() if k not in skip}
    if llm.available():
        txt = llm.generate("You are a startup mentor. Rewrite each section crisply; keep numbers exactly.",
                           "\n".join(f"{k}: {v}" for k, v in st["pitch"].items()), "")
        if txt:
            st["pitch"]["LLM polish"] = txt


def reviewer(st):
    missing = [s for s in SECTIONS if not st["pitch"].get(s, "").strip()]
    st["missing"] = missing
    st["trace"].append(f"Reviewer: {len(SECTIONS)-len(missing)}/{len(SECTIONS)} sections complete" + (f", missing {missing}" if missing else ""))


class State(TypedDict, total=False):
    name: str
    idea: str
    inputs: dict
    category: str
    market: dict
    econ: dict
    tips: list
    crit: dict
    pitch: dict
    missing: list
    rounds: int
    trace: Annotated[list, operator.add]   # reducer: each node appends to the trace


def _node(fn, *extra):
    """Wrap a plain agent function as a LangGraph node (returns state updates)."""
    def node(s):
        t = dict(s)
        t["trace"] = []
        fn(t, *extra)
        return t
    return node


def _writer_node(s):
    t = dict(s)
    t["trace"] = []
    if s.get("pitch"):
        t["rounds"] = s.get("rounds", 0) + 1
        t["trace"].append(f"Edge: reviewer -> writer (revision {t['rounds']})")
    writer(t)
    return t


def _route(s):
    """Conditional edge after the Reviewer."""
    return "writer" if s["missing"] and s.get("rounds", 0) < 2 else END


def build_graph(index):
    g = StateGraph(State)
    g.add_node("planner", _node(planner))
    g.add_node("tools", _node(tool_step))
    g.add_node("researcher", _node(researcher, index))
    g.add_node("critic", _node(critic))
    g.add_node("writer", _writer_node)
    g.add_node("reviewer", _node(reviewer))
    g.set_entry_point("planner")
    for a, b in [("planner", "tools"), ("tools", "researcher"), ("researcher", "critic"),
                 ("critic", "writer"), ("writer", "reviewer")]:
        g.add_edge(a, b)
    g.add_conditional_edges("reviewer", _route, {"writer": "writer", END: END})
    return g.compile()


def run(name, idea, inputs, index):
    st = build_graph(index).invoke({"name": name, "idea": idea, "inputs": inputs, "trace": [], "rounds": 0})
    st["trace"].append("Edge: reviewer approved -> END")
    kb = " ".join(c["text"] for c in st["tips"]).lower()
    adv = [l for l in (st["pitch"]["Risks"] + "\n" + st["pitch"]["30-day plan"]).split("\n") if l.strip()]
    st["grounded"] = round(sum(l[2:].lower() in kb for l in adv) / len(adv), 2) if adv else 0
    st["completeness"] = round((len(SECTIONS) - len(st["missing"])) / len(SECTIONS), 2)
    return st
