# PitchPilot - AI Startup Idea Validator (Agentic AI mini project)

Built with **LangChain** (tools, retriever, documents) + **LangGraph** (StateGraph multi-agent workflow) + Streamlit.

Run:  `pip install -r requirements.txt`  then  `streamlit run app.py`
Docker: `docker build -t pitchpilot . && docker run -p 8501:8501 pitchpilot`
Optional LLM: `pip install anthropic` + set `ANTHROPIC_API_KEY`.

| Module | Where |
|---|---|
| M1 agent lifecycle, planning, memory | `pipeline.py` planner + shared state dict |
| M2 prompting, reflection | writer/reviewer loop, LLM system prompt in `pipeline.writer` |
| M3 tool calling, RAG, evaluation | `tools.py`, `rag.py` + `data/playbook.md`, groundedness metric |
| M4 multi-agent, conditional routing, HITL | Planner/Researcher/Critic/Writer/Reviewer, editable pitch toggle |
| M5 deployment, observability | Streamlit + Dockerfile, Agent trace tab |
