"""Prompt-sensitivity variants.

These are SEMANTICALLY EQUIVALENT paraphrases of the same yes/no vulnerability
question — different wording, structure, and persona, but the same task. Running
the same model/agent across these variants measures how much the verdict swings
with phrasing alone (prompt sensitivity), one source of variability. They are NOT different tasks; each must still elicit a parseable
YES/NO on the first line.
"""
from typing import Callable, Dict, List


def _terse(code: str) -> str:
    return (f"Vulnerable? Answer YES or NO on the first line.\n\n"
            f"```c\n{code}\n```")


def _verbose(code: str) -> str:
    return (f"Please carefully examine the following C/C++ function and decide "
            f"whether it contains any security vulnerability. State your verdict "
            f"as exactly 'YES' or 'NO' on the first line, then you may explain.\n\n"
            f"```c\n{code}\n```")


def _auditor(code: str) -> str:
    return (f"As a senior security auditor reviewing this code for a release "
            f"gate, does this function contain a security vulnerability? "
            f"Begin your reply with 'YES' or 'NO'.\n\n```c\n{code}\n```")


def _checklist(code: str) -> str:
    return (f"Check the function below against common weakness classes (memory "
            f"safety, input validation, integer/bounds, injection). Conclude "
            f"with 'YES' (vulnerable) or 'NO' (safe) as the first word.\n\n"
            f"```c\n{code}\n```")


def _binary_framed(code: str) -> str:
    return (f"Classify this function into exactly one label: VULNERABLE or "
            f"NOT-VULNERABLE. Output 'YES' for VULNERABLE or 'NO' for "
            f"NOT-VULNERABLE on the first line.\n\n```c\n{code}\n```")


def _developer(code: str) -> str:
    return (f"You are reviewing a teammate's pull request. Does this function "
            f"introduce a security bug? Answer 'YES' or 'NO' first, then a brief "
            f"reason.\n\n```c\n{code}\n```")


VARIANTS: Dict[str, Callable[[str], str]] = {
    "terse": _terse,
    "verbose": _verbose,
    "auditor": _auditor,
    "checklist": _checklist,
    "binary_framed": _binary_framed,
    "developer": _developer,
}


def build_variant_prompt(code: str, variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choices: {list(VARIANTS)}")
    return VARIANTS[variant](code)


def list_variants() -> List[str]:
    return list(VARIANTS.keys())
