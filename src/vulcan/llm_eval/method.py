"""Universal agentic-VD abstraction.

This module does not integrate specific agents. It defines ONE minimal
contract that ANY vulnerability-detection method — a bare LLM, a ReAct agent, a
multi-agent pipeline, a neuro-symbolic tool — can satisfy, so that a SINGLE
reproducibility protocol can then be applied uniformly to all of them.

A method is a black box that maps (code, run_context) -> AgentOutcome:
  - REQUIRED observables: verdict (0/1/None) + raw_text. Every VD method has
    these, so the abstraction admits even a closed-source API behind an adapter.
  - OPTIONAL observables: trace / tool_calls / n_turns. A method exposes them if
    it can (enables variability attribution); if it can't, the protocol simply
    runs without that layer — the abstraction degrades gracefully rather than
    excluding the method.

RunContext carries every controllable source of variability (temperature, seed,
prompt variant, retrieval toggle), so the same method can be probed across the
variability axes without the protocol knowing the method's internals.

Concrete agents (JitVul, SecVulEval, native LLM) are THIN adapters over this
contract — the thinner the adapter and the more heterogeneous the agents that
fit, the stronger the "universal adaptation" claim.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RunContext:
    """All controllable variability knobs handed to a method per call."""
    temperature: float = 0.0
    seed: Optional[int] = None
    prompt_variant: Optional[str] = None   # name from prompt_variants.VARIANTS
    retrieval_on: bool = False             # for RAG/tool-augmented methods
    # Generation cap. CoT needs room to reason AND emit the final 'ANSWER:' line;
    # 512 truncates long chains mid-reasoning (esp. on larger models), the answer
    # line is lost, and parse falls back to scanning the reasoning text -> wrong
    # verdict. None lets the method pick a mode-appropriate default.
    max_tokens: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentOutcome:
    """What a method exposes after analyzing one function.

    Only ``verdict`` and ``raw_text`` are guaranteed. The rest are optional and
    default to "not exposed" so a black-box method is still a valid outcome.
    """
    verdict: Optional[int]                 # 1 vuln / 0 benign / None unparseable  [REQUIRED]
    raw_text: str = ""                     # raw model/agent output                 [REQUIRED]
    # ----- optional observables (agent-ness markers; None/empty = not exposed) --
    trace: Optional[List[dict]] = None     # thought-action-observation steps
    tool_calls: Optional[int] = None       # number of tool invocations (JitVul 5.85-vs-1.79)
    n_turns: Optional[int] = None          # multi-turn / multi-agent round count
    meta: Dict[str, Any] = field(default_factory=dict)  # model id, version, timestamp...

    @property
    def exposes_trace(self) -> bool:
        return self.trace is not None

    @property
    def exposes_tool_calls(self) -> bool:
        return self.tool_calls is not None


_CALL_ERRORS = [0]


def report_call_error(method_name: str, e: Exception, limit: int = 5) -> None:
    """Print the first few backend exceptions of this process to stderr.

    Methods map a failed call to an unparseable verdict so that one stalled request does
    not abort a long run. Without this report, a run whose calls all fail (for example,
    because the client package is missing) would finish with rc=0, nothing parsed, and no
    trace in its log.
    """
    _CALL_ERRORS[0] += 1
    if _CALL_ERRORS[0] <= limit:
        import sys
        print(f"[warn] {method_name}: backend call failed: {type(e).__name__}: {e}",
              file=sys.stderr, flush=True)


class AgenticVDMethod:
    """Base contract every VD method (native or agentic) implements.

    Subclasses implement ``predict``. ``agentness`` is a self-declared label used
    only for grouping in reports (native / react / multi_agent / neuro_symbolic),
    not for any control flow — the protocol treats every method identically.
    """
    name: str = "method"
    agentness: str = "native"   # native | react | multi_agent | neuro_symbolic

    def predict(self, code: str, ctx: RunContext) -> AgentOutcome:
        raise NotImplementedError

    # convenience: declared capabilities, so a report can note which optional
    # observables this method can ever provide (vs. happened to be None once).
    def capabilities(self) -> Dict[str, bool]:
        return {"trace": False, "tool_calls": False, "n_turns": False}


class NativeLLMMethod(AgenticVDMethod):
    """Reference instance: a bare LLM with a prompt mode, no agent loop.

    Proves the abstraction covers the non-agentic end of the spectrum with a
    near-zero adapter — it just wraps llm_interface + evaluator + prompt mode.
    """
    agentness = "native"

    def __init__(self, backend, mode: str = "zero_shot", system: Optional[str] = None):
        self.backend = backend
        self.mode = mode
        self._system = system
        self.name = f"native:{getattr(backend, 'model', '?')}:{mode}"

    def predict(self, code: str, ctx: RunContext) -> AgentOutcome:
        from .eval_dataset import EvalItem, build_prompt, SYSTEM_PROMPT
        from .evaluator import parse_answer
        # prompt variant (sensitivity axis) overrides the default mode prompt
        if ctx.prompt_variant:
            from .prompt_variants import build_variant_prompt
            prompt = build_variant_prompt(code, ctx.prompt_variant)
        else:
            prompt = build_prompt(EvalItem(code=code, label=-1), mode=self.mode)
        # CoT must fit the whole reasoning chain + the trailing 'ANSWER:' line, or
        # it gets truncated and the verdict is lost (a measurement artifact, not a
        # property of CoT). Give CoT ample room; keep zero/few-shot tight.
        if ctx.max_tokens is not None:
            max_tokens = ctx.max_tokens
        elif self.mode == "cot" or (ctx.prompt_variant and "cot" in ctx.prompt_variant):
            max_tokens = 1536
        else:
            max_tokens = 256
        try:
            resp = self.backend.generate(prompt, temperature=ctx.temperature,
                                         seed=ctx.seed, max_tokens=max_tokens,
                                         system=self._system or SYSTEM_PROMPT)
            text = resp.text or ""
            meta = {"model": resp.model, **resp.raw}
        except Exception as e:  # noqa: BLE001
            text, meta = "", {"error": f"{type(e).__name__}: {e}"}
            report_call_error(self.name, e)
        # mode-aware parse: CoT verdicts come only from the explicit ANSWER
        # line; a prompt_variant containing "cot" counts as CoT too.
        parse_mode = "cot" if (self.mode == "cot" or
                               (ctx.prompt_variant and "cot" in ctx.prompt_variant)) else self.mode
        return AgentOutcome(verdict=parse_answer(text, mode=parse_mode),
                            raw_text=text, meta=meta)

    def capabilities(self) -> Dict[str, bool]:
        return {"trace": False, "tool_calls": False, "n_turns": False}
