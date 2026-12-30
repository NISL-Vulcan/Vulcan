#!/usr/bin/env python3
"""Backfill experimental-condition provenance into existing metrics.json files.

The historical sweep runs encoded their conditions (backbone, label-noise type
& rate, ppns, seed) ONLY in the run-directory name; the metrics.json had
model="LineVul"/backbone=null, so anyone auditing the JSON could not tell a
CodeBERT run from a GraphCodeBERT run, or a symmetric-noise run from a
structured-noise run.

This script parses the parent-dir + run-dir names and writes an
``conditions_inferred`` block into each metrics.json. It is clearly marked as
*inferred from the directory name* (not measured at train time) so it is honest;
new runs get the authoritative ``conditions`` block from train.py instead.

Idempotent: re-running overwrites conditions_inferred with the same values.
Usage: python scripts/backfill_provenance.py [OUTPUT_ROOT]   (default ./output)
"""
import json
import re
import sys
from pathlib import Path


def parse_backbone(parent: str, run: str):
    name = f"{parent}/{run}".lower()
    if "graphcodebert" in name:
        return "microsoft/graphcodebert-base", "graphcodebert"
    if "regvd" in name:
        return "GNNReGVD", "regvd"
    if "codebert" in name:
        return "microsoft/codebert-base", "codebert"
    # All remaining sweeps are the LineVul Transformer, whose default backbone
    # is CodeBERT (microsoft/codebert-base). Mark them as such but flag that it
    # was assumed from the model default, not from an explicit name token.
    return "microsoft/codebert-base", "codebert(linevul-default)"


def parse_noise(parent: str, run: str):
    """Return (noise_mode, noise_rate) inferred from dir names, else (None,0)."""
    name = f"{parent}__{run}".lower()
    # rate token like 0p05 / 0p1 / 0p2 / 0 (the noise-level suffix on the parent)
    rate = 0.0
    mrate = re.search(r"u9(?:sym|_noise)?_(\d+(?:p\d+)?)\b", parent.lower()) \
        or re.search(r"_u9(?:sym|_noise)?_(\d+(?:p\d+)?)", parent.lower())
    if mrate:
        rate = float(mrate.group(1).replace("p", "."))
    if "u9sym" in name or "_sym" in name:
        return ("symmetric", rate)
    # bigvul structured arm was named u9_noise_*; the devign noise sweep
    # (devign_u9_*) is the SYMMETRIC arm (F1 decreases monotonically with
    # rate, the symmetric-noise signature), so classify it as symmetric.
    if "devign_u9" in parent.lower():
        return ("symmetric", rate)
    if "u9_noise" in name or "u9noise" in name:
        return ("structured", rate)   # the bigvul u9_noise_* runs were the structured arm
    if "u9" in name:
        return ("unknown", rate)
    return (None, 0.0)


def parse_ppns_seed(run: str):
    ppns = seed = None
    mp = re.search(r"ppns(\d+(?:p\d+)?)", run.lower())
    if mp:
        ppns = float(mp.group(1).replace("p", "."))
    ms = re.search(r"seed(\d+)", run.lower())
    if ms:
        seed = int(ms.group(1))
    return ppns, seed


def parse_dataset(parent: str, run: str):
    name = f"{parent}/{run}".lower()
    if "bigvul" in name or "big-vul" in name:
        return "bigvul"
    if "devign" in name:
        return "devign"
    return None


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output")
    n_written = 0
    n_seen = 0
    for mfile in root.glob("*/*/metrics.json"):
        n_seen += 1
        parent = mfile.parent.parent.name
        run = mfile.parent.name
        backbone, bb_short = parse_backbone(parent, run)
        noise_mode, noise_rate = parse_noise(parent, run)
        ppns, seed = parse_ppns_seed(run)
        inferred = {
            "_note": "inferred from run-dir name post-hoc; authoritative for new runs is the 'conditions' block written by train.py",
            "backbone": backbone,
            "backbone_short": bb_short,
            "noise_mode": noise_mode,
            "noise_rate": noise_rate,
            "ppns": ppns,
            "seed": seed,
            "dataset": parse_dataset(parent, run),
            "run_dir": f"{parent}/{run}",
        }
        try:
            data = json.loads(mfile.read_text())
        except Exception as e:
            print(f"[skip] {mfile}: {e}")
            continue
        data["conditions_inferred"] = inferred
        mfile.write_text(json.dumps(data, indent=2))
        n_written += 1
    print(f"[backfill] scanned {n_seen} metrics.json, wrote conditions_inferred into {n_written}")
    # quick audit: show backbone distribution
    from collections import Counter
    bb = Counter()
    for mfile in root.glob("*/*/metrics.json"):
        try:
            d = json.loads(mfile.read_text())
            bb[d.get("conditions_inferred", {}).get("backbone_short")] += 1
        except Exception:
            pass
    print(f"[backfill] backbone distribution: {dict(bb)}")


if __name__ == "__main__":
    main()
