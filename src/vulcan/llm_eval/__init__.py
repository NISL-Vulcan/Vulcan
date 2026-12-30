"""LLM / agentic vulnerability-detection evaluation.

Measures the *distributional reproducibility* of LLM and agentic VD across a
spectrum of agent-ness (native LLM -> self-built ReAct -> external agents), using
the framework's stats (CI) and similarity (MMD) backbones.
"""
from .llm_interface import LLMResponse, LLMBackend, get_backend
from .eval_dataset import EvalItem, build_eval_set, build_prompt, SYSTEM_PROMPT
from .evaluator import (
    ItemPrediction, parse_answer, evaluate_items, compute_metrics,
)
from .repro_metrics import (
    StabilityResult, prediction_stability, metric_ci,
    distribution_distance, protocol_report,
)
from .prompt_variants import VARIANTS, build_variant_prompt, list_variants
from .method import (
    AgenticVDMethod, NativeLLMMethod, AgentOutcome, RunContext,
)
from .repeat_driver import run_reproducibility, run_once, save_report

__all__ = [
    "LLMResponse", "LLMBackend", "get_backend",
    "EvalItem", "build_eval_set", "build_prompt", "SYSTEM_PROMPT",
    "ItemPrediction", "parse_answer", "evaluate_items", "compute_metrics",
    "StabilityResult", "prediction_stability", "metric_ci",
    "distribution_distance", "protocol_report",
    "VARIANTS", "build_variant_prompt", "list_variants",
    # universal agentic-VD abstraction + protocol driver
    "AgenticVDMethod", "NativeLLMMethod", "AgentOutcome", "RunContext",
    "run_reproducibility", "run_once", "save_report",
]
