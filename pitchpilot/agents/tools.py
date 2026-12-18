"""Tool calling: exact maths the agents must NOT guess."""


def market_size(total_users, reach_pct, price_month):
    tam = total_users * price_month * 12
    sam = tam * reach_pct / 100
    som = sam * 0.05          # realistic 5% capture in first years
    return {"TAM": tam, "SAM": sam, "SOM": som}


def unit_economics(price_month, churn_pct, cac):
    churn = max(churn_pct, 0.1) / 100
    ltv = price_month / churn
    return {"LTV": round(ltv), "CAC": cac, "LTV_CAC": round(ltv / cac, 2) if cac else 0,
            "payback_months": round(cac / price_month, 1) if price_month else 0,
            "lifetime_months": round(1 / churn, 1)}


def inr(x):
    if x >= 1e7:
        return f"Rs {x/1e7:.1f} Cr"
    if x >= 1e5:
        return f"Rs {x/1e5:.1f} L"
    return f"Rs {x:,.0f}"


# ---- LangChain tools (function calling) ----
from langchain_core.tools import tool


@tool
def market_size_tool(total_users: int, reach_pct: float, price_month: float) -> dict:
    """Compute TAM, SAM and SOM in rupees per year from users, reachable percent and monthly price."""
    return market_size(total_users, reach_pct, price_month)


@tool
def unit_economics_tool(price_month: float, churn_pct: float, cac: float) -> dict:
    """Compute LTV, CAC, LTV/CAC ratio and payback months."""
    return unit_economics(price_month, churn_pct, cac)
