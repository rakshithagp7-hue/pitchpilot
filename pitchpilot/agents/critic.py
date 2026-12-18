"""Critic agent: scores the idea on 5 dimensions (0-20 each) using explainable rules."""
import re

PROBLEM = "problem struggle pain hard difficult waste expensive slow confusing stress miss lose cost time manual".split()
DIFF = "unlike only first better unique ai personalized automatic automated smart instant cheaper faster".split()


def _hits(text, words):
    t = set(re.findall(r"[a-z]+", text.lower()))
    return sum(w in t for w in words)


def critique(idea, inputs, market, econ):
    s, why = {}, {}
    h = _hits(idea, PROBLEM)
    s["Problem clarity"] = min(20, 6 + h * 5)
    why["Problem clarity"] = f"{h} pain-point words found" + ("" if h else " - state WHO suffers and HOW")
    h = _hits(idea, DIFF)
    s["Differentiation"] = min(20, 5 + h * 5)
    why["Differentiation"] = f"{h} differentiator words found" + ("" if h else " - say why you beat alternatives")
    s["Market size"] = 20 if market["SOM"] >= 1e7 else 14 if market["SOM"] >= 1e6 else 8
    why["Market size"] = f"SOM = {market['SOM']:,.0f} per year"
    r = econ["LTV_CAC"]
    s["Unit economics"] = 20 if r >= 3 else 14 if r >= 1.5 else 6
    why["Unit economics"] = f"LTV/CAC = {r} (healthy is 3+)"
    words = len(idea.split())
    s["Clarity of pitch"] = 18 if 15 <= words <= 80 else 10
    why["Clarity of pitch"] = f"{words} words (ideal 15-80)"
    total = sum(s.values())
    verdict = "GO - build an MVP" if total >= 75 else "ITERATE - fix the weakest area first" if total >= 55 else "PIVOT - rethink the idea"
    weakest = min(s, key=s.get)
    return {"scores": s, "why": why, "total": total, "verdict": verdict, "weakest": weakest}
