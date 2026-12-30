#!/usr/bin/env python3
"""Semi-automatic reasoning-hallucination proxy from CoT transcripts.

The paper's LLM story is about reproducibility: does the model give the same
answer under resampling? This adds a companion question about the *reasoning*:
when the model does give the same verdict, does it cite the same evidence, or
does it confabulate a different "culprit" each run? Unstable evidence is a
reasoning-hallucination signal, and we expect it to track verdict instability
(flip rate) since both come from the same non-deterministic reasoning.

The proxy is fully internal. No CWE database, no API whitelist, no human labels.
For each item we collect, per repeat, the set of code symbols the model cites in
its reasoning, restricted to symbols that ACTUALLY appear in that item's source.
That restriction is the whole trick: it keeps genuine evidence citations
(function/variable names lifted from the code) and drops English prose nouns
(``buffer``, ``errors``, ``conditions``) that a bare identifier scan would
mislabel as fabricated. Evidence stability is the mean pairwise Jaccard of those
per-repeat symbol sets. Low stability means the model keeps changing which part
of the code it blames.

We report, over all items in a (method, temperature) cell:
  - evidence_stability: mean pairwise Jaccard of cited-symbol sets (higher=steadier)
  - grounding_rate: fraction of the model's call-form symbol mentions that are
    real code symbols (lower=more ungrounded name-dropping; a coarse companion)
  - flip_rate: verdict disagreement across repeats (from the verdicts already in
    the transcript), so the two can be correlated within one artifact.
Then, across cells, Spearman(evidence_stability, flip_rate) — the headline: does
reasoning that wanders also flip its verdict?

Usage:
  python scripts/hallucination_proxy.py \
      output/llm_n300_qwen32b_tr/transcripts/*.jsonl \
      --out output/hallucination_proxy.json
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from itertools import combinations


# Symbols the model cites: backtick-quoted tokens, or call-form ``name(``.
# We only keep these two forms because they are how the model points at code,
# not how it writes prose. Grounding against the source removes the rest.
_CITE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`|\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(")
_CODE_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def cited_symbols(text):
    """Every symbol the model points at, in backticks or as a call."""
    out = set()
    for a, b in _CITE.findall(text or ""):
        s = a or b
        if s:
            out.add(s)
    return out


def code_symbols(code):
    return set(_CODE_IDENT.findall(code or ""))


def jaccard(a, b):
    if not a and not b:
        return 1.0          # two empty evidence sets agree vacuously
    u = a | b
    if not u:
        return 1.0
    return len(a & b) / len(u)


def flip_rate(verdicts):
    """Fraction of repeat-pairs that disagree, over parseable verdicts."""
    vs = [v for v in verdicts if v is not None]
    if len(vs) < 2:
        return 0.0
    pairs = list(combinations(vs, 2))
    disagree = sum(1 for x, y in pairs if x != y)
    return disagree / len(pairs)


def spearman(xs, ys):
    """Rank correlation without scipy (small n, ties broken by average rank)."""
    n = len(xs)
    if n < 3:
        return None

    def ranks(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def analyze_cell(rows, codes):
    """rows: transcript lines for ONE (method, temp). Returns per-item lists of
    evidence stability, grounding rate, and flip rate."""
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["idx"]].append(r)
    stabilities, groundings, flips = [], [], []
    for idx, reps in by_item.items():
        reps = sorted(reps, key=lambda r: r["repeat"])
        sym_sets = [cited_symbols(r.get("raw_text", "")) for r in reps]
        verdicts = [r.get("verdict") for r in reps]
        # grounding needs the source; supplied via --code-parquet. When present,
        # evidence = symbols the repeat cites AND that exist in the code (drops
        # prose nouns). When absent, evidence = all cited symbols.
        code_syms = codes.get(idx)
        if code_syms is not None:
            ev_sets = [s & code_syms for s in sym_sets]
            total = sum(len(s) for s in sym_sets)
            if total:
                groundings.append(sum(len(s) for s in ev_sets) / total)
        else:
            ev_sets = sym_sets
        if len(ev_sets) >= 2:
            js = [jaccard(a, b) for a, b in combinations(ev_sets, 2)]
            stabilities.append(sum(js) / len(js))
        flips.append(flip_rate(verdicts))
    return stabilities, groundings, flips, len(by_item)


def load_codes(parquet_path, seed, n):
    """Rebuild the eval set to recover each item's source (for grounding)."""
    import sys
    from pathlib import Path
    src = Path(__file__).resolve().parent.parent / "src"
    sys.path.insert(0, str(src))
    from vulcan.llm_eval import build_eval_set
    items = build_eval_set(parquet_path, n=n, seed=seed)
    return {int(it.idx): code_symbols(it.code) for it in items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcripts", nargs="+", help="transcript jsonl file(s)/globs")
    ap.add_argument("--code-parquet", default=None,
                    help="eval parquet to recover source for symbol grounding")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="output/hallucination_proxy.json")
    args = ap.parse_args()

    paths = []
    for p in args.transcripts:
        paths.extend(sorted(glob.glob(p)) or [p])

    codes = {}
    if args.code_parquet:
        codes = load_codes(args.code_parquet, args.seed, args.n)
        print(f"[proxy] recovered source for {len(codes)} items (grounding on)")

    # group all lines by (method, temp)
    cells = defaultdict(list)
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                cells[(r["method"], r["temp"])].append(r)

    report = {"cells": [], "grounding_enabled": bool(codes)}
    all_stab = []
    all_flip = []
    for (method, temp), rows in sorted(cells.items()):
        stab_g, grnd, flips, n_items = analyze_cell(rows, codes)
        cell = {
            "method": method,
            "temp": temp,
            "n_items": n_items,
            "evidence_stability_mean": round(sum(stab_g) / len(stab_g), 4) if stab_g else None,
            "grounding_rate_mean": round(sum(grnd) / len(grnd), 4) if grnd else None,
            "flip_rate_mean": round(sum(flips) / len(flips), 4) if flips else None,
        }
        report["cells"].append(cell)
        if cell["evidence_stability_mean"] is not None and cell["flip_rate_mean"] is not None:
            all_stab.append(cell["evidence_stability_mean"])
            all_flip.append(cell["flip_rate_mean"])
        print(f"[proxy] {method} T={temp}: "
              f"evidence_stability={cell['evidence_stability_mean']} "
              f"grounding={cell['grounding_rate_mean']} "
              f"flip={cell['flip_rate_mean']} (n={cell['n_items']})")

    rho = spearman(all_stab, all_flip)
    report["spearman_stability_vs_flip"] = round(rho, 4) if rho is not None else None
    print(f"[proxy] Spearman(evidence_stability, flip_rate) across "
          f"{len(all_stab)} cells = {report['spearman_stability_vs_flip']}")

    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"[proxy] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
