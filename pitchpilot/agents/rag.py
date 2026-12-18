"""Module 3 - RAG: chunking + TF-IDF vector index (pure Python, no downloads).
Swap `Index` for ChromaDB/FAISS + embeddings in production (see README)."""
import glob, math, os, re
from collections import Counter

STOP = set("a an the is are was were of to in on for and or what how do does can i my me you your be it at by "
           "with from as that this which when who will should there any about tell".split())


def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def tok(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class Index:
    def __init__(self, folder):
        self.chunks = []
        for path in sorted(glob.glob(os.path.join(folder, "*.md"))):
            src = os.path.basename(path)[:-3]
            for block in re.split(r"\n(?=## )", open(path, encoding="utf8").read()):
                block = block.strip()
                if block and not block.startswith("# "):
                    self.chunks.append({"source": src, "text": block})
        docs = [Counter(tok(c["text"])) for c in self.chunks]
        n = len(docs)
        df = Counter(t for d in docs for t in d)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counter):
        v = {t: c * self.idf.get(t, 1.0) for t, c in counter.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, query, k=3):
        q = self._vec(Counter(tok(query)))
        scored = [(sum(w * v.get(t, 0) for t, w in q.items()), i) for i, v in enumerate(self.vecs)]
        scored.sort(reverse=True)
        return [{**self.chunks[i], "score": round(s, 3)} for s, i in scored[:k] if s > 0]


# ---- LangChain integration: expose the index as a LangChain Retriever ----
from typing import Any
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class PlaybookRetriever(BaseRetriever):
    index: Any
    k: int = 4

    def _get_relevant_documents(self, query, *, run_manager=None):
        return [Document(page_content=c["text"], metadata={"source": c["source"], "score": c["score"]})
                for c in self.index.search(query, k=self.k)]
