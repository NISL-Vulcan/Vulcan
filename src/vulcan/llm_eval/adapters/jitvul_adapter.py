"""Thin adapter: JitVul ReAct agent -> AgenticVDMethod.

JitVul (alperen21/JitVul, ACL'25) is a langchain ReAct agent whose
`evaluation_pipeline.agent.Agent.predict(input_text) -> (vuln_pred, cwe)` uses
callgraph tools (get_callers/get_callees/get_function_body) over its own
repository-level benchmark.

This adapter is deliberately THIN: it only (1) maps our (code, RunContext) onto
JitVul's expected input, and (2) maps JitVul's output — plus the langchain
agent's intermediate_steps — onto an AgentOutcome (verdict + raw_text + the
optional tool_calls/trace observables). The reproducibility protocol then treats
JitVul exactly like any other AgenticVDMethod. The thinness is the point: a
repo-level langchain agent fits the same contract as a bare LLM.

Two modes:
  - mode="native_benchmark": run JitVul on its OWN benchmark samples (faithful to
    the authors; callgraph context intact; variability is real).
  - mode="function_level": feed a single function from our bigvul/devign set,
    with callgraph tools degraded to empty/no-op context (unified eval set; lets
    JitVul be compared head-to-head with native LLM and traditional ML).

Real execution needs JitVul's env (langchain + its LLM backend + OpenAI key);
this file is the adapter skeleton — `_ensure_agent` lazy-builds the real agent.
"""
from typing import Optional

from ..method import AgenticVDMethod, AgentOutcome, RunContext


class JitVulMethod(AgenticVDMethod):
    agentness = "react"

    def __init__(self, llm_spec: str = "openai:gpt-4o-mini",
                 mode: str = "function_level",
                 jitvul_code_path: Optional[str] = None,
                 benchmark_item: Optional[dict] = None,
                 prompt_mode: str = "plain"):
        """
        Args:
            llm_spec: backend spec for JitVul's LLM. 'openai:<model>' -> ChatOpenAI
                (honours OPENAI_BASE_URL, so it also drives an ollama OpenAI-
                compatible endpoint); 'ollama:<model>' -> ChatOllama.
            mode: 'function_level' | 'native_benchmark'.
            jitvul_code_path: path to the cloned JitVul/code (for sys.path import).
            benchmark_item: a JitVul benchmark record (for native_benchmark mode).
            prompt_mode: 'plain' -> JitVul construct_prompt, 'cot' -> construct_cot_prompt.
        """
        self.llm_spec = llm_spec
        self.mode = mode
        self.jitvul_code_path = jitvul_code_path
        self.benchmark_item = benchmark_item
        self.prompt_mode = prompt_mode
        self._agent = None
        self._agent_key = None   # (temperature, seed) the cached agent is built for
        self._prompt_fn = None
        self.name = f"jitvul:{llm_spec}:{mode}:{prompt_mode}"

    def capabilities(self):
        # JitVul is a langchain ReAct agent -> exposes tool calls + a step trace.
        return {"trace": True, "tool_calls": True, "n_turns": True}

    def _make_llm(self, ctx: RunContext):
        """Build a langchain chat model from llm_spec, the way JitVul's own
        controller.select_llm does (ChatOpenAI / ChatOllama)."""
        kind, _, model = self.llm_spec.partition(":")
        if kind == "ollama":
            from langchain_ollama import ChatOllama  # type: ignore
            return ChatOllama(model=model or "llama3.1", temperature=ctx.temperature)
        # default: OpenAI-compatible (also drives ollama's /v1 via OPENAI_BASE_URL)
        from langchain_openai import ChatOpenAI  # type: ignore
        kw = {"model": model or "gpt-4o-mini", "temperature": ctx.temperature}
        # gpt-5 family rejects custom temperature/seed; let it default.
        if model.startswith("gpt-5"):
            kw.pop("temperature", None)
        elif ctx.seed is not None:
            kw["seed"] = ctx.seed
        return ChatOpenAI(**kw)

    def _ensure_agent(self, ctx: RunContext):
        """Build the real JitVul langchain ReAct agent for THIS ctx.

        Uses JitVul's OWN Agent + REACT_TOOLS + prompt builders (zero re-implementation).
        In function_level mode we drop a minimal current_session.json so the
        callgraph tools degrade to empty context instead of crashing (we have a
        single function, not a repo call graph).

        Note: the agent's LLM bakes in ctx.temperature/ctx.seed at build
        time, so it must be REBUILT whenever those change. Caching on the whole
        (temperature, seed) key means the temperature sweep / per-repeat seeds are
        honoured.
        The heavy sys.path imports stay module-level cached, so rebuild is cheap.
        """
        key = (ctx.temperature, ctx.seed)
        if self._agent is not None and self._agent_key == key:
            return
        import sys
        if self.jitvul_code_path and self.jitvul_code_path not in sys.path:
            sys.path.insert(0, self.jitvul_code_path)
        # JitVul's real components — the eval_pipeline package imports tools as
        # top-level modules (main.py does `from tools import REACT_TOOLS`), so add
        # the package dir to sys.path too.
        import os
        pkg = os.path.join(self.jitvul_code_path, "evaluation_pipeline") \
            if self.jitvul_code_path else "evaluation_pipeline"
        if pkg not in sys.path:
            sys.path.insert(0, pkg)
        from agent import Agent              # type: ignore  (JitVul's real Agent)
        from tools import REACT_TOOLS        # type: ignore  (JitVul's real tools)
        from prompt import construct_prompt, construct_cot_prompt  # type: ignore
        self._prompt_fn = construct_cot_prompt if self.prompt_mode == "cot" else construct_prompt

        # function_level: no repo call graph. JitVul's callgraph tools read
        # module-global session.caller_graph/callee_graph/function_bodies, which
        # default to None and crash on .get(). We seed them with empty dicts via
        # JitVul's OWN util.create_session, so the tools return [] / "" (graceful
        # degradation) — exactly the "single function, no repo context" case.
        if self.mode == "function_level":
            from util import create_session  # type: ignore  (JitVul's real fn)
            create_session({}, {}, {})

        llm = self._make_llm(ctx)
        self._agent = Agent(llm, REACT_TOOLS)
        self._agent_key = key   # remember which (temperature, seed) this agent is for

    def _build_input(self, code: str) -> str:
        """Wrap the function in JitVul's OWN prompt (construct_prompt/cot)."""
        if self.mode == "native_benchmark" and self.benchmark_item:
            return self.benchmark_item.get("input", code)
        return self._prompt_fn(code)

    def predict(self, code: str, ctx: RunContext) -> AgentOutcome:
        try:
            self._ensure_agent(ctx)
            input_text = self._build_input(code)
            # JitVul's Agent.predict returns (vulnerability_prediction, cwe) where
            # vulnerability_prediction is already 0/1. To also capture the ReAct
            # trace (tool_calls / n_turns observables) we invoke the underlying
            # langchain executor ourselves with return_intermediate_steps, then
            # apply JitVul's own @@VULNERABLE@@ parsing on the output.
            exec_ = self._agent.agent  # langchain AgentExecutor built by JitVul
            try:
                exec_.return_intermediate_steps = True
            except Exception:
                pass
            resp = exec_.invoke(input_text)
            output = resp.get("output", "") if isinstance(resp, dict) else str(resp)
            steps = resp.get("intermediate_steps", []) if isinstance(resp, dict) else []
            # Note: use JitVul's EXACT binary rule (agent.py Agent.predict):
            #   "@@vulnerable@@" in output.lower() -> 1, else 0. Strictly binary,
            #   NO None abstention class — the real artifact never abstains, so an
            #   invented None would fabricate fake "refusals", drop items from F1,
            #   and mis-report parse_rate. Only a genuinely empty response (agent
            #   crash / no output at all) is None (unparseable).
            verdict = None if not output.strip() else (
                1 if "@@vulnerable@@" in output.lower() else 0)
            cwe = None
            if "@@CWE:" in output:
                try:
                    s = output.index("@@CWE:") + len("@@CWE: ")
                    cwe = output[s:output.index("@@", s)].strip()
                except ValueError:
                    pass
            trace = ([{"action": str(a), "observation": str(o)} for a, o in steps]
                     if steps else None)
            return AgentOutcome(
                verdict=verdict,
                raw_text=output,
                trace=trace,
                tool_calls=len(steps) if steps else 0,
                n_turns=len(steps) if steps else 0,
                meta={"cwe": cwe, "llm": self.llm_spec, "mode": self.mode,
                      "prompt_mode": self.prompt_mode},
            )
        except Exception as e:  # noqa: BLE001 — real env may hiccup; degrade, don't crash
            return AgentOutcome(verdict=None, raw_text="",
                                meta={"error": str(e), "mode": self.mode})
