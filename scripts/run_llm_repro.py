#!/usr/bin/env python3
"""Distributional-reproducibility experiment driver.

Runs the SAME reproducibility protocol across a spectrum of methods (native LLM,
JitVul ReAct agent, SecVulEval multi-agent pipeline) on one shared CVE eval set,
so the protocol's three layers + the variability observables are directly
comparable across the agent-ness spectrum. That uniform treatment of
heterogeneous methods is the contribution.

Needs API keys / agent envs to actually run; with --dry it builds the methods
and exercises the pipeline plumbing without real LLM calls.

Usage:
  OPENAI_API_KEY=... OPENAI_BASE_URL=... \
  python scripts/run_llm_repro.py \
      --data data/datasets/bigvul/test.parquet \
      --n 300 --repeats 10 --temps 0.0 0.5 1.0 \
      --methods native jitvul secvuleval \
      --jitvul-path data/agent-artifacts/JitVul/code \
      --secvuleval-path data/agent-artifacts/SecVulEval \
      --out output/llm_repro
"""
import argparse
import json
import sys
from pathlib import Path


def build_methods(names, args, repo_src):
    sys.path.insert(0, str(repo_src))
    from vulcan.llm_eval import get_backend, NativeLLMMethod
    from vulcan.llm_eval.adapters import JitVulMethod, SecVulEvalMethod
    methods = []
    for nm in names:
        if nm == "native":
            backend = get_backend(args.backend)
            for mode in args.prompt_modes:
                m = NativeLLMMethod(backend, mode=mode)
                methods.append(m)
        elif nm == "rag":
            # live retrieval-augmented native LLM
            from vulcan.llm_eval.rag import TfidfRetriever, RAGNativeLLMMethod
            backend = get_backend(args.backend)
            retr = TfidfRetriever(args.rag_corpus)
            methods.append(RAGNativeLLMMethod(backend, retr, k=args.rag_k, tag=args.rag_tag))
        elif nm == "jitvul":
            methods.append(JitVulMethod(llm_spec=args.backend, mode="function_level",
                                        jitvul_code_path=args.jitvul_path))
        elif nm in ("secvuleval", "secvuleval_noval"):
            # SecVulEval wants the FULL model name for its OpenAI-compatible call.
            # Only strip a leading backend-kind prefix ('openai:'/'ollama:'), NOT
            # the model's own colon (e.g. 'qwen2.5-coder:32b' must stay intact).
            b = args.backend
            for pref in ("openai:", "ollama:"):
                if b.startswith(pref):
                    b = b[len(pref):]
                    break
            # secvuleval_noval = Validation-agent ablation (Detection verdict only)
            methods.append(SecVulEvalMethod(model=b, secvuleval_path=args.secvuleval_path,
                                            use_context_agent=False,
                                            use_validation=(nm == "secvuleval")))
        else:
            print(f"[run] unknown method {nm!r}; skipping")
    return methods


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="parquet eval source")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--temps", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    ap.add_argument("--methods", nargs="+", default=["native", "jitvul", "secvuleval"])
    ap.add_argument("--backend", default="openai:gpt-4o-mini")
    ap.add_argument("--prompt-modes", nargs="+", default=["zero_shot", "cot"])
    ap.add_argument("--jitvul-path", default=None)
    ap.add_argument("--secvuleval-path", default=None)
    ap.add_argument("--idx-file", default=None,
                    help="JSON with 'subset_idx': run only these items of the eval set")
    ap.add_argument("--prompt-variant", default=None,
                    help="run all methods under one prompt variant (sensitivity axis)")
    ap.add_argument("--transcript", action="store_true",
                    help="persist per-item raw outputs (transcripts/<method>.jsonl) "
                         "for the hallucination-proxy analysis")
    ap.add_argument("--out", default="output/llm_repro")
    ap.add_argument("--repo-src", default=None)
    ap.add_argument("--dry", action="store_true", help="build methods, skip real runs")
    ap.add_argument("--sampling", default="cwe_quota", choices=["cwe_quota", "label_stratified", "pairs"],
                    help="label_stratified = plain random n/2 + n/2 sample; "
                         "pairs = n/2 random vulnerable/fixed pairs from a PrimeVul paired split")
    ap.add_argument("--rag-corpus", default=None, help="parquet retrieval corpus for method 'rag'")
    ap.add_argument("--rag-k", type=int, default=3)
    ap.add_argument("--rag-tag", default="rag", help="name tag, e.g. rag_full / rag_deleaked")
    ap.add_argument("--seed-mode", default="shared", choices=["shared", "per_item"],
                    help="shared: repeat r sends seed 3407+r with every item; "
                         "per_item: each (repeat, item) request gets its own seed, hashed from "
                         "(3407+r, item idx) and recorded in the transcript")
    args = ap.parse_args()

    repo_src = Path(args.repo_src) if args.repo_src else (Path(__file__).resolve().parent.parent / "src")
    sys.path.insert(0, str(repo_src))
    from vulcan.llm_eval import build_eval_set, run_reproducibility

    if args.sampling == "label_stratified":
        from vulcan.llm_eval.eval_dataset import build_label_stratified_set
        items = build_label_stratified_set(args.data, n_per_class=args.n // 2, seed=3407)
    elif args.sampling == "pairs":
        from vulcan.llm_eval.eval_dataset import build_paired_set
        items = build_paired_set(args.data, n_pairs=args.n // 2, seed=3407)
    else:
        items = build_eval_set(args.data, n=args.n, seed=3407)
    if args.idx_file:
        # keep a fixed subset of the eval set; idx stays the position in the full set,
        # so transcripts remain comparable item by item with full-set runs
        keep = set(json.loads(Path(args.idx_file).read_text())["subset_idx"])
        items = [it for it in items if it.idx in keep]
        if len(items) != len(keep):
            raise SystemExit(f"--idx-file: {len(keep)} idx requested, {len(items)} found")
    print(f"[run] eval set: {len(items)} items "
          f"({sum(i.label for i in items)} vuln / {len(items)-sum(i.label for i in items)} benign)")

    methods = build_methods(args.methods, args, repo_src)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "_run_args.json").write_text(json.dumps(vars(args), indent=2))

    # Incremental progress sink: one JSON line per finished repeat, flushed
    # immediately, so a long run is monitorable (the per-method JSON only lands
    # when a whole method is done; stdout is block-buffered under nohup).
    prog_path = out_root / "_progress.jsonl"

    def _progress(ev):
        ev = dict(ev)
        with open(prog_path, "a") as pf:
            pf.write(json.dumps(ev) + "\n")
            pf.flush()
        print(f"[prog] {ev['method']} T={ev['temp']} "
              f"rep {ev['repeat']}/{ev['n_repeats']} f1={ev['f1']} "
              f"parsed={ev['parsed']}/{ev['n_items']}", flush=True)

    spectrum = {}
    for m in methods:
        print(f"\n##### {m.name} (agentness={m.agentness}) #####", flush=True)
        if args.dry:
            print("  [dry] built; skipping runs")
            spectrum[m.name] = {"agentness": m.agentness, "capabilities": m.capabilities()}
            continue
        transcript_path = None
        if args.transcript:
            tdir = out_root / "transcripts"
            tdir.mkdir(parents=True, exist_ok=True)
            transcript_path = str(tdir / f"{m.name.replace(':','_').replace('/','_')}.jsonl")
        rep = run_reproducibility(m, items, temperatures=args.temps,
                                  n_repeats=args.repeats,
                                  prompt_variant=args.prompt_variant,
                                  progress=_progress,
                                  transcript_path=transcript_path,
                                  seed_mode=args.seed_mode)
        spectrum[m.name] = rep
        (out_root / f"{m.name.replace(':','_').replace('/','_')}.json").write_text(
            json.dumps(rep, indent=2))
        # quick console summary
        for t, r in rep["by_temperature"].items():
            v = r.get("variability", {})
            tc = v.get("tool_calls", {}).get("mean")
            print(f"  T={t}: flip={r['stability']['flip_rate']:.2f} "
                  f"ci_width={r['metric']['ci_width']:.3f} "
                  f"repro={r['distributionally_reproducible']} "
                  f"tool_calls={tc if tc is not None else '-'}")

    (out_root / "spectrum.json").write_text(json.dumps(spectrum, indent=2))
    print(f"\n[run] spectrum across {len(methods)} methods -> {out_root / 'spectrum.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
