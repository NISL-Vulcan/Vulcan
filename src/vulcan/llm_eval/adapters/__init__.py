"""Thin adapters that make external agents satisfy the AgenticVDMethod contract.

Each adapter wraps a published agent (JitVul ReAct, SecVulEval multi-agent) so
the reproducibility protocol can treat it identically to any other method. The
thinness of these adapters — and the heterogeneity of the agents they fit — is
the evidence for the framework's universal adaptation of agentic VD.
"""
from .jitvul_adapter import JitVulMethod
from .secvuleval_adapter import SecVulEvalMethod

__all__ = ["JitVulMethod", "SecVulEvalMethod"]
