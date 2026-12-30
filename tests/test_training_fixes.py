"""Regression tests for the corrected trainer path and the options of the corrected rerun."""
import copy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from vulcan.framework.datasets import linevul as linevul_data
from vulcan.framework.models import LineVul as linevul_mod

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "configs" / "experiments"


# ---- LineVul returns logits and ignores padding ------------------------------

def _tiny_linevul(monkeypatch):
    cfg = RobertaConfig(vocab_size=50, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=16, max_position_embeddings=40, num_labels=2, pad_token_id=1)

    class _Config:
        @staticmethod
        def from_pretrained(*a, **k):
            return copy.deepcopy(cfg)

    class _Model:
        @staticmethod
        def from_pretrained(*a, **k):
            return RobertaForSequenceClassification(cfg)

    class _Tokenizer:
        @staticmethod
        def from_pretrained(*a, **k):
            return object()

    monkeypatch.setattr(linevul_mod, "MODEL_CLASSES", {"dummy": (_Config, _Model, _Tokenizer)})
    torch.manual_seed(0)
    return linevul_mod.LineVul(encoder=None, config=None, tokenizer="dummy",
                               args={"config_name": "", "model_name_or_path": "dummy"}).eval()


def test_linevul_trainer_path_returns_logits(monkeypatch):
    model = _tiny_linevul(monkeypatch)
    with torch.no_grad():
        model.classifier.out_proj.bias.copy_(torch.tensor([3.0, -2.0]))
        x = torch.tensor([[0, 5, 6, 2], [0, 7, 8, 2]])
        out = model(x)
        _, prob = model(x, labels=torch.tensor([0, 1]))
    assert not torch.allclose(out.sum(-1), torch.ones(2), atol=1e-3)
    assert torch.allclose(torch.softmax(out, -1), prob, atol=1e-6)


def test_linevul_trainer_path_masks_padding(monkeypatch):
    model = _tiny_linevul(monkeypatch)
    with torch.no_grad():
        short = model(torch.tensor([[0, 5, 6, 2]]))
        padded = model(torch.tensor([[0, 5, 6, 2] + [1] * 12]))
    assert torch.allclose(short, padded, atol=1e-5)


# ---- loader options: neg_cap and train_total ---------------------------------

class _FakeTokenizer:
    cls_token, sep_token, pad_token_id, name_or_path = "<s>", "</s>", 1, "fake"

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()

    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, tokens):
        return [2 + len(t) for t in tokens]


@pytest.fixture
def load(tmp_path, monkeypatch):
    n_pos, n_neg = 40, 400
    df = pd.DataFrame({"func": [f"int f{i} ( )" for i in range(n_pos + n_neg)],
                       "target": [1] * n_pos + [0] * n_neg})
    path = tmp_path / "train.parquet"
    df.to_parquet(path)
    monkeypatch.setenv("VULCAN_TOKEN_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(linevul_data, "MODEL_CLASSES", {"fake": (None, None, _FakeTokenizer)})

    def _load(**kw):
        args = dict(train_data_file=str(path), eval_data_file=str(path), test_data_file=str(path),
                         block_size=16, training_percent=1.0, use_word_level_tokenizer=False, **kw)
        ds = linevul_data.LineVul("", "train", "fake", None, args)
        labels = df["target"].to_numpy()[ds.row_ids]
        return ds.row_ids, int(labels.sum()), int((labels == 0).sum())
    return _load


def test_neg_cap_limits_negatives_and_is_reproducible(load):
    rows, pos, neg = load(ppns=1.0, neg_cap=20, seed=1)
    assert (pos, neg) == (20, 20)
    assert rows == load(ppns=1.0, neg_cap=20, seed=1)[0]
    assert load(ppns=1.0, seed=1)[1:] == (40, 40)


def test_train_total_fixes_size_and_ratio(load):
    assert load(ppns=1.0, train_total=60, seed=1)[1:] == (30, 30)
    assert load(ppns=0.2, train_total=60, seed=1)[1:] == (10, 50)
    small = set(load(ppns=1.0, train_total=20, seed=1)[0])
    assert small < set(load(ppns=1.0, train_total=60, seed=1)[0])


# ---- queue -------------------------------------------------------------------

def _queue():
    spec = importlib.util.spec_from_file_location("run_queue", REPO / "scripts/experiments/run_queue.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name,n", [("corrected_rerun", 724), ("ratio_loss_settings", 306), ("balanced_only", 5)])
def test_every_manifest_job_builds_its_config(name, n, tmp_path, monkeypatch):
    rq = _queue()
    safe_load, bases = rq.yaml.safe_load, {}

    def cached_load(f):  # parse each base file once; build_cfg deep-copies the result
        if f.name not in bases:
            bases[f.name] = safe_load(f)
        return bases[f.name]
    monkeypatch.setattr(rq.yaml, "safe_load", cached_load)
    jobs = [json.loads(line) for line in open(CONFIGS / f"{name}.jsonl")]
    assert len(jobs) == n == len({j["id"] for j in jobs})
    for job in jobs:
        cfg, _ = rq.build_cfg(job, REPO, tmp_path, tmp_path, "cuda")
        for path, v in (job.get("cfg_set") or {}).items():
            node = cfg
            for key in path.split("."):
                node = node[key]
            assert node == v
        args = cfg["DATASET"]["PARAMS"]["args"]
        assert "${DATA}" not in json.dumps(cfg)
        for k in ("neg_cap", "train_total"):
            assert args.get(k) == job["args"].get(k)
