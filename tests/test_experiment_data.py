"""Experiment data helpers: PrimeVul pair sampling, commit-grouped split, backbone override,
and the confident-learning label arm. Synthetic data only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "experiments"))

from vulcan.llm_eval.eval_dataset import build_paired_set  # noqa: E402


def _paired_parquet(tmp_path, n_pairs=20, malformed=True):
    rows = []
    for j in range(n_pairs):
        rows.append({"func": f"int v{j}() {{ bad(); }}", "target": 1, "commit_id": f"c{j}", "CWE ID": "CWE-787"})
        rows.append({"func": f"int v{j}() {{ ok(); }}", "target": 0, "commit_id": f"c{j}", "CWE ID": "CWE-787"})
    if malformed:  # two vulnerable rows from different commits: not a pair
        rows += [{"func": "x", "target": 1, "commit_id": "m1", "CWE ID": ""},
                 {"func": "y", "target": 1, "commit_id": "m2", "CWE ID": ""}]
    p = tmp_path / "paired.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)
    return p


def test_paired_set_keeps_whole_pairs_and_is_reproducible(tmp_path):
    p = _paired_parquet(tmp_path)
    items = build_paired_set(str(p), n_pairs=8, seed=3407)
    assert len(items) == 16
    assert [it.idx for it in items] == list(range(16))
    for j in range(8):
        a, b = items[2 * j], items[2 * j + 1]
        assert {a.label, b.label} == {0, 1}
        assert a.code.split("(")[0] == b.code.split("(")[0]          # same function, two versions
    again = build_paired_set(str(p), n_pairs=8, seed=3407)
    assert [i.code for i in again] == [i.code for i in items]
    other = build_paired_set(str(p), n_pairs=8, seed=1)
    assert [i.code for i in other] != [i.code for i in items]


def test_paired_set_rejects_oversized_request(tmp_path):
    p = _paired_parquet(tmp_path, n_pairs=5)
    with pytest.raises(ValueError):
        build_paired_set(str(p), n_pairs=6)


def test_commit_group_split_never_splits_a_commit(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for c in range(400):
        for _ in range(int(rng.integers(1, 6))):
            rows.append({"processed_func": f"f{len(rows)}", "target": int(rng.random() < 0.2),
                         "commit_id": f"c{c}", "CVE ID": f"CVE-20{10 + c % 9}-{c}"})
    df = pd.DataFrame(rows)
    src = tmp_path / "src"
    src.mkdir()
    n = len(df)
    df.iloc[: int(n * .8)].to_parquet(src / "train.parquet", index=False)
    df.iloc[int(n * .8): int(n * .9)].to_parquet(src / "val.parquet", index=False)
    df.iloc[int(n * .9):].to_parquet(src / "test.parquet", index=False)
    out = tmp_path / "cg"
    subprocess.run([sys.executable, str(REPO / "scripts" / "prepare_temporal_split.py"), "--data", str(src),
                    "--out", str(out), "--mode", "commit_group", "--seed", "3407"], check=True,
                   capture_output=True)
    parts = {s: pd.read_parquet(out / f"{s}.parquet") for s in ("train", "val", "test")}
    assert sum(len(p) for p in parts.values()) == n
    sets = {s: set(p.commit_id) for s, p in parts.items()}
    assert not (sets["train"] & sets["test"]) and not (sets["train"] & sets["val"]) and not (sets["val"] & sets["test"])
    assert abs(len(parts["train"]) - n * .8) <= .03 * n and abs(len(parts["val"]) - n * .1) <= .03 * n
    prev = {s: p.target.mean() for s, p in parts.items()}
    assert max(prev.values()) - min(prev.values()) < 0.05            # label-stratified across splits
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["mode"] == "commit_group"


def test_run_queue_applies_backbone_override(tmp_path):
    from run_queue import build_cfg
    job = {"id": "backbone/primevul/linevul/unixcoder__native_seed3407", "base": "configs/experiments/linevul.yaml",
           "seed": 3407, "args": {"train_data_file": "${DATA}/x.parquet", "ppns": None,
                                  "tokenizer_name": "microsoft/unixcoder-base"},
           "model_args": {"model_name_or_path": "microsoft/unixcoder-base"}}
    cfg, _ = build_cfg(job, REPO, tmp_path, tmp_path / "out", "cpu")
    assert cfg["MODEL"]["PARAMS"]["args"]["model_name_or_path"] == "microsoft/unixcoder-base"
    assert cfg["DATASET"]["PARAMS"]["args"]["tokenizer_name"] == "microsoft/unixcoder-base"
    assert "ppns" not in cfg["DATASET"]["PARAMS"]["args"]


def test_confident_learning_arm_keeps_top_scored_positives(tmp_path):
    import prepare_extra_splits as splits
    ds, runs = tmp_path / "datasets", tmp_path / "runs"
    (ds / "bigvul_lq").mkdir(parents=True)
    rng = np.random.default_rng(1)
    n = 300
    target = (rng.random(n) < 0.3).astype(int)
    ver = np.where(target == 0, 0.0, np.where(rng.random(n) < 0.4, 1.0, np.nan))
    tr = pd.DataFrame({"processed_func": [f"f{i}" for i in range(n)], "target": target,
                       "commit_id": [f"c{i // 2}" for i in range(n)], "lq_verified": ver})
    tr.to_parquet(ds / "bigvul_lq" / "train.parquet", index=False)
    splits.prep_lqcv(ds)
    true_score = rng.random(n)
    for f in range(5):
        held = pd.read_parquet(ds / "bigvul_lqcv" / f"fold{f}" / "heldout.parquet")
        d = runs / "lqcv" / f"bigvul_lqcv_fold{f}" / "linevul" / "native_seed3407"
        d.mkdir(parents=True)
        with open(d / f"predictions_fold{f}_heldout.jsonl", "w") as fp:
            for r, (lab, row) in enumerate(zip(held["target"], held["__lq_row__"])):
                fp.write(json.dumps({"i": r, "row": r, "label": int(lab), "pred": 0,
                                     "score": float(true_score[row])}) + "\n")
    rep = splits.build_cl(ds, runs)
    out = pd.read_parquet(ds / "bigvul_lq" / "train_cl.parquet")
    k = int((ver == 1).sum())
    assert rep["kept"] == k and int((out["lq_cl"] == 1).sum()) == k
    assert (out.loc[out.target == 0, "lq_cl"] == 0).all()
    pos = np.flatnonzero(target == 1)
    expect = set(pos[np.argsort(-true_score[pos], kind="stable")[:k]].tolist())
    assert set(np.flatnonzero(out["lq_cl"].to_numpy() == 1).tolist()) == expect
    assert np.allclose(out["oof_score"].to_numpy(), true_score)
