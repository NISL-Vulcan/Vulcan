#!/usr/bin/env python3
"""Controlled study of a closed-weight model (gpt-5.5).

Keeps the model, items, prompts and token budgets fixed and varies only the execution
settings the API exposes (gpt-5.5 accepts only the default temperature, so temperature
cannot be varied):

  default        temperature 1, no seed, default reasoning effort
  seed           + fixed seed 3407
  seed_noreason  + fixed seed 3407 and reasoning_effort="none" (no hidden reasoning)

Calls go to a version-pinned Azure deployment (gpt-5.5 2026-04-24, no auto-upgrade),
so the contrasts are not confounded by model updates during the run. Prompt template,
system prompt, verdict parser and token budgets (256 zero-shot / 1536 CoT) are those
of the main protocol. Optional: the six paraphrase variants of the prompt-sensitivity
study (zero-shot, default setting). Each call records served model, finish reason and
reasoning-token usage. Resumable.

Usage:
  AZURE_OPENAI_ENDPOINT=https://<res>.cognitiveservices.azure.com \
  python scripts/experiments/run_closed_model.py --eval ../data/llm_eval/bigvul_237.jsonl \
      --deployment <deployment> --out output/closed_model/bigvul_237.jsonl
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))
from vulcan.llm_eval.eval_dataset import EvalItem, build_prompt, SYSTEM_PROMPT  # noqa: E402
from vulcan.llm_eval.evaluator import parse_answer  # noqa: E402
from vulcan.llm_eval.llm_interface import get_backend  # noqa: E402
from vulcan.llm_eval.prompt_variants import build_variant_prompt, list_variants  # noqa: E402

SETTINGS = {
    "default":       {},
    "seed":          {"seed": 3407},
    "noreason":      {"reasoning_effort": "none"},
    "seed_noreason": {"seed": 3407, "reasoning_effort": "none"},
    "low":           {"reasoning_effort": "low"},
}
DEFAULT_MAX_TOKENS = {"zero_shot": 256, "cot": 1536}   # NativeLLMMethod defaults
_wlock = threading.Lock()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="jsonl with code,label,cwe,idx")
    ap.add_argument("--deployment", required=True, help="Azure deployment name")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--modes", nargs="+", default=["zero_shot", "cot"])
    ap.add_argument("--variants", nargs="*", default=[],
                    help="paraphrase variants (zero-shot, default setting); 'all' = the six variants")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", nargs="*", default=[],
                    help="per-setting budget overrides, e.g. default=4096 (zero-shot) default_cot=8192")
    a = ap.parse_args()
    overrides = dict(kv.split("=") for kv in a.max_tokens)

    def budget(mode, s):
        key = s if mode == "zero_shot" else f"{s}_cot"
        return int(overrides.get(key, DEFAULT_MAX_TOKENS[mode]))
    variants = list_variants() if a.variants == ["all"] else a.variants

    items = [json.loads(l) for l in open(a.eval)][: a.limit or None]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            r = json.loads(l)
            if not r.get("error"):
                done.add((r["mode"], r["prompt_variant"], r["setting"], r["repeat"], r["idx"]))

    cells = [(m, None, s) for m in a.modes for s in a.settings] + \
            [("zero_shot", v, "default") for v in variants]
    backend = get_backend(f"azure:{a.deployment}")
    backend._ensure()
    jobs = [(m, v, s, rep, it) for (m, v, s) in cells for rep in range(a.repeats) for it in items
            if (m, v, s, rep, it["idx"]) not in done]
    print(f"[closed] {len(items)} items, cells={cells}, {a.repeats} repeats -> {len(jobs)} calls", flush=True)

    def call(job):
        mode, variant, s, rep, it = job
        params = SETTINGS[s]
        prompt = build_variant_prompt(it["code"], variant) if variant else \
            build_prompt(EvalItem(code=it["code"], label=-1), mode=mode)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        t0, meta, text = time.time(), {}, ""
        for attempt in range(6):            # transient 429/5xx: back off and retry
            try:
                r = backend._client.chat.completions.create(
                    model=a.deployment, messages=msgs,
                    max_completion_tokens=budget(mode, s), **params)
                text = r.choices[0].message.content or ""
                u = r.usage
                det = getattr(u, "completion_tokens_details", None) if u else None
                meta = {"served_model": r.model, "finish_reason": r.choices[0].finish_reason,
                        "response_id": r.id, "created": r.created,
                        "system_fingerprint": r.system_fingerprint,
                        "completion_tokens": getattr(u, "completion_tokens", None) if u else None,
                        "reasoning_tokens": getattr(det, "reasoning_tokens", None) if det else None}
                break
            except Exception as e:  # noqa: BLE001
                meta = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                if "400" in str(e):
                    break
                time.sleep(2 ** attempt)
        return {"method": f"azure:{a.deployment}:{mode}", "deployment": a.deployment, "mode": mode,
                "prompt_variant": variant, "setting": s, "request_params": params,
                "temp": 1.0, "seed": params.get("seed"), "repeat": rep,
                "idx": it["idx"], "label": int(it["label"]), "cwe": it.get("cwe"),
                "verdict": parse_answer(text, mode="cot" if mode == "cot" else "zero_shot"),
                "raw_text": text, "max_completion_tokens": budget(mode, s),
                "latency_s": round(time.time() - t0, 2), **meta}

    ok = err = 0
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fp:
        futs = [ex.submit(call, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            with _wlock:
                fp.write(json.dumps(r) + "\n")
                fp.flush()
            err += bool(r.get("error"))
            ok += not r.get("error")
            if k % 300 == 0 or k == len(futs):
                print(f"[closed] {k}/{len(futs)} ok={ok} err={err}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
