"""Thin adapter: SecVulEval 5-agent pipeline -> AgenticVDMethod.

SecVulEval (basimbd/SecVulEval) is a multi-agent pipeline:
  Normalization -> Planning -> Context -> Detection -> Validation
where DetectionAgent returns {"is_vulnerable": bool, "vuln_statements": [...]}.

This adapter is THIN: it drives the pipeline and maps its output onto an
AgentOutcome. The optional observables come naturally from the multi-agent
structure — n_turns = number of agents in the chain, tool_calls ~ ContextAgent's
symbol-lookup iterations. That a 5-agent statement-level pipeline fits the SAME
AgenticVDMethod contract as a bare LLM and a single ReAct agent is exactly the
universality the framework claims.

Note: SecVulEval is statement-level. For head-to-head comparison with our
function-level methods we collapse its statement verdict to a function-level
verdict (vulnerable iff any statement flagged). Real execution needs SecVulEval's
env (openai/anthropic + tree-sitter + symbol backend); this is the skeleton —
`_ensure_pipeline` lazy-builds the real agents.

The published PlanningAgent stores its temperature but does not pass it to the
model call, which then samples at 0.1. See scripts/experiments/patches/README.md
for the correction.
"""
from typing import Optional

from ..method import AgenticVDMethod, AgentOutcome, RunContext


class SecVulEvalMethod(AgenticVDMethod):
    agentness = "multi_agent"

    def __init__(self, model: str = "gpt-4o-mini",
                 secvuleval_path: Optional[str] = None,
                 use_context_agent: bool = True,
                 use_validation: bool = True):
        self.model = model
        self.secvuleval_path = secvuleval_path
        self.use_context_agent = use_context_agent
        # use_validation lets us ABLATE the Validation agent: the pipeline-vs-ReAct
        # reproducibility gap is hypothesised to come from SecVulEval's
        # self-checking Validation step. Running with use_validation=False
        # (Detection verdict only) isolates whether the review agent is what
        # lowers flip_rate — turning "structure > depth" from an n=1 anecdote
        # into a controlled ablation on the SAME method.
        self.use_validation = use_validation
        self._agents = None
        self._agents_key = None   # (temperature,) the cached agents are built for
        self.name = f"secvuleval:{model}" + ("" if use_validation else ":noval")

    def capabilities(self):
        # multi-agent pipeline -> n_turns (chain length) + context-lookup iters
        return {"trace": True, "tool_calls": True, "n_turns": True}

    def _ensure_pipeline(self, ctx: RunContext):
        # Note: agents bake ctx.temperature into their LLM calls at build
        # time; rebuild when temperature changes so the temperature sweep is
        # real. Cheap — the heavy
        # part is the module import, which Python caches.
        key = (ctx.temperature,)
        if self._agents is not None and self._agents_key == key:
            return
        import sys
        if self.secvuleval_path and self.secvuleval_path not in sys.path:
            sys.path.insert(0, self.secvuleval_path)
        # SecVulEval's REAL agents (zero re-implementation of the pipeline logic).
        from agents.normalization_agent import NormalizationAgent  # type: ignore
        from agents.planning_agent import PlanningAgent            # type: ignore
        from agents.detection_agent import DetectionAgent          # type: ignore
        from agents.validation_agent import ValidationAgent        # type: ignore
        t = ctx.temperature
        self._agents = {
            "normalization": NormalizationAgent(),
            "planning": PlanningAgent(model=self.model, temperature=t),
            "detection": DetectionAgent(model=self.model, temperature=t),
        }
        # Validation agent (the self-check step) — ablatable via use_validation.
        if self.use_validation:
            self._agents["validation"] = ValidationAgent(model=self.model, temperature=t)
        # ContextAgent needs a repo-level symbol backend. In function_level mode
        # (single function, no repo) we skip it and pass empty context — the
        # analog of JitVul's degraded call graph. use_context_agent=True only if a
        # SymbolBackend is available.
        if self.use_context_agent:
            from agents.context_agent import ContextAgent          # type: ignore
            self._agents["context"] = ContextAgent(model=self.model, temperature=t)
        self._agents_key = key   # remember which temperature these agents are for

    def predict(self, code: str, ctx: RunContext) -> AgentOutcome:
        try:
            self._ensure_pipeline(ctx)
            A = self._agents
            steps = []
            # 1) Normalization.run -> {src, compact_ast:{ast,line_map}, vuln_type}
            norm = A["normalization"].run(code, file_type="c", vuln_type=None)
            # Note: real NormalizationAgent returns the cleaned code under
            # 'src' (NOT 'clean_code'); the orchestrator feeds norm['src'] downstream.
            clean_code = norm.get("src", code)
            # Note: every downstream agent expects the INNER ast string, not
            # the {ast,line_map} wrapper. The real orchestrator passes
            # compact_ast=norm['compact_ast']['ast']; passing the whole dict stuffs
            # the full line_map into the prompt and shifts the AST truncation
            # boundary, changing what the LLM sees on every call (Vulcan wiring
            # variance, not SecVulEval behaviour).
            compact_ast = (norm.get("compact_ast") or {}).get("ast", "")
            steps.append({"agent": "normalization"})
            # 2) Planning(clean_code, compact_ast) -> {summary, checklist}
            plan = A["planning"](clean_code=clean_code, compact_ast=compact_ast)
            summary = plan.get("summary", "") if isinstance(plan, dict) else ""
            checklist = plan.get("checklist", []) if isinstance(plan, dict) else []
            steps.append({"agent": "planning"})
            # 3) Context(clean_code, compact_ast, planning_plan) -> context
            #    (skipped in function_level -> empty context)
            context = {}
            if "context" in A:
                context = A["context"](clean_code=clean_code, compact_ast=compact_ast,
                                       planning_plan=plan) or {}
                steps.append({"agent": "context"})
            # 4) Detection(...) -> {is_vulnerable, vuln_statements}
            det = A["detection"](clean_code=clean_code, compact_ast=compact_ast,
                                 summary=summary, checklist=checklist, context=context)
            steps.append({"agent": "detection"})
            # 5) Validation(...) re-checks Detection's verdict
            final = det
            if "validation" in A:
                try:
                    final = A["validation"](clean_code=clean_code, compact_ast=compact_ast,
                                            summary=summary, checklist=checklist,
                                            context=context, detection_out=det) or det
                    steps.append({"agent": "validation"})
                except Exception:
                    final = det  # validation optional; fall back to detection

            # statement-level -> function-level: vulnerable iff flagged
            is_vuln = final.get("is_vulnerable") if isinstance(final, dict) else None
            verdict = (1 if is_vuln else 0) if is_vuln is not None else None
            stmts = final.get("vuln_statements") if isinstance(final, dict) else None
            return AgentOutcome(
                verdict=verdict,
                raw_text=str(final),
                trace=steps,
                tool_calls=len(stmts) if stmts else 0,   # flagged statements as tool-ish signal
                n_turns=len(steps),                       # number of agents that actually ran
                meta={"model": self.model, "vuln_statements": stmts,
                      "n_agents": len(steps)},
            )
        except Exception as e:  # noqa: BLE001 — real env may hiccup; degrade, don't crash
            return AgentOutcome(verdict=None, raw_text="", meta={"error": str(e)})
