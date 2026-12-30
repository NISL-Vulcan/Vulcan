"""Live retrieval-augmented detection.

scripts/run_b4_overlap.py measures retrieval contamination statically (overlap between the evaluation
set and a retrieval corpus). This module runs the retrieval live: for each function,
the k most similar corpus functions (TF-IDF cosine over code tokens) are inserted,
with their labels, into the few-shot template (eval_dataset.few_shot_prompt),
and the base LLM classifies the function. Comparing a corpus that contains exact
duplicates of evaluation functions (the full training split) with a de-leaked corpus
measures how much contamination inflates live RAG scores.
"""
from typing import List, Optional

import numpy as np
import pandas as pd

from .eval_dataset import EvalItem, SYSTEM_PROMPT, few_shot_prompt
from .method import NativeLLMMethod, AgentOutcome, RunContext, report_call_error

_TOKEN = r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|\+\+|--|&&|\|\||<<|>>|[^\sA-Za-z0-9_]"


class TfidfRetriever:
    def __init__(self, corpus_parquet: str, max_chars: int = 4000):
        from sklearn.feature_extraction.text import TfidfVectorizer
        df = pd.read_parquet(corpus_parquet)
        col = "processed_func" if "processed_func" in df.columns else "func"
        self.codes = df[col].astype(str).tolist()
        self.labels = df["target"].astype(int).to_numpy()
        self.max_chars = max_chars
        self.vec = TfidfVectorizer(token_pattern=_TOKEN, lowercase=False, max_features=200000,
                                   sublinear_tf=True, dtype=np.float32)
        self.X = self.vec.fit_transform(self.codes)

    def topk(self, code: str, k: int) -> List[EvalItem]:
        q = self.vec.transform([code])
        sims = (self.X @ q.T).toarray().ravel()
        idx = np.argpartition(-sims, k)[:k]
        idx = idx[np.argsort(-sims[idx])]
        # long neighbours are truncated so the prompt stays within the model context
        return [EvalItem(code=self.codes[i][: self.max_chars], label=int(self.labels[i]))
                for i in idx]


class RAGNativeLLMMethod(NativeLLMMethod):
    agentness = "native+rag"

    def __init__(self, backend, retriever: TfidfRetriever, k: int = 3, tag: str = "rag",
                 system: Optional[str] = None):
        super().__init__(backend, mode="few_shot", system=system)
        self.retriever, self.k = retriever, k
        self.name = f"native:{getattr(backend, 'model', '?')}:{tag}{k}"

    def predict(self, code: str, ctx: RunContext) -> AgentOutcome:
        from .evaluator import parse_answer
        prompt = few_shot_prompt(code, self.retriever.topk(code, self.k))
        try:
            resp = self.backend.generate(prompt, temperature=ctx.temperature, seed=ctx.seed,
                                         max_tokens=ctx.max_tokens or 256,
                                         system=self._system or SYSTEM_PROMPT)
            text, meta = resp.text or "", {}
        except Exception as e:  # noqa: BLE001
            text, meta = "", {"error": f"{type(e).__name__}: {e}"}
            report_call_error(self.name, e)
        verdict = parse_answer(text, mode="few_shot")
        return AgentOutcome(verdict=verdict, raw_text=text, meta=meta)
