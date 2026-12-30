#!/usr/bin/env python3
"""Score the trained LineVul checkpoint on the shared LLM evaluation set.

Materializes output/b3_eval_n237.json, the artifact behind the claim that a
task-specific fine-tuned detector reaches vulnerable-class F1 0.884 on the same
237 Big-Vul functions used by the LLM/agentic study, and 0.865 on the
leakage-free subset (42% of the set exactly matches training functions, so the
raw score is recorded but never reported alone).

Run on the training host (needs torch + the trained ckpt):
  python scripts/run_b3_eval.py \
      --cfg configs/_b3_linevul.yaml \
      --ckpt output/b3_linevul_ckpt/LineVul__LineVul.pth \
      --data data/datasets/bigvul/test.parquet \
      --n 300 --seed 3407 --out output/b3_eval_n237.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def f1_binary(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/_b3_linevul.yaml")
    ap.add_argument("--ckpt", default="output/b3_linevul_ckpt/LineVul__LineVul.pth")
    ap.add_argument("--data",
                    default="data/datasets/bigvul/test.parquet")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--out", default="output/b3_eval_n237.json")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import pandas as pd
    import torch
    import yaml
    from vulcan.framework.model import get_model
    from vulcan.framework.utils.leakage_utils import exact_hash
    from vulcan.llm_eval.eval_dataset import build_eval_set
    from vulcan.framework.models.modules.transformers.transformers import MODEL_CLASSES

    cfg = yaml.safe_load(open(args.cfg))
    model_cfg = cfg["MODEL"]
    ds_args = cfg["DATASET"]["PARAMS"]["args"]
    block_size = int(ds_args.get("block_size", 400))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. the SAME eval set as the LLM/agentic study (deterministic)
    items = build_eval_set(args.data, n=args.n, seed=args.seed)

    # 2. model + tokenizer exactly as the LineVul training path builds them
    model = get_model(model_cfg)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval()
    _, _, tok_cls = MODEL_CLASSES[cfg["DATASET"]["PARAMS"]["tokenizer"]]
    tokenizer = tok_cls.from_pretrained("microsoft/graphcodebert-base",
                                        do_lower_case=None)

    def encode(code):
        toks = tokenizer.tokenize(str(code))[: block_size - 2]
        ids = tokenizer.convert_tokens_to_ids(
            [tokenizer.cls_token] + toks + [tokenizer.sep_token])
        ids += [tokenizer.pad_token_id] * (block_size - len(ids))
        return ids

    preds = []
    with torch.no_grad():
        for i in range(0, len(items), args.batch):
            batch = items[i:i + args.batch]
            x = torch.tensor([encode(it.code) for it in batch],
                             dtype=torch.long, device=device)
            logits = model(x)
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())

    labels = [it.label for it in items]

    # 3. leakage mask: exact-hash overlap with the checkpoint's TRAIN split
    train_df = pd.read_csv(ds_args["train_data_file"])
    fcol = "processed_func" if "processed_func" in train_df.columns else "func"
    train_hashes = {exact_hash(c) for c in train_df[fcol].astype(str)}
    leaked = [exact_hash(it.code) in train_hashes for it in items]

    f1_all, p_all, r_all = f1_binary(labels, preds)
    un_lab = [l for l, k in zip(labels, leaked) if not k]
    un_prd = [p for p, k in zip(preds, leaked) if not k]
    f1_un, p_un, r_un = f1_binary(un_lab, un_prd)

    out = {
        "_claim": ("fine-tuned LineVul on the same evaluation footing; "
                   "the de-leaked (unseen) F1 is the reported figure"),
        "ckpt": args.ckpt,
        "eval_source": args.data,
        "n": len(items),
        "seed": args.seed,
        "block_size": block_size,
        "overall": {"f1": round(f1_all, 4), "precision": round(p_all, 4),
                    "recall": round(r_all, 4),
                    "note": ("inflated by exact train-test duplicates; "
                             "never report alone")},
        "leaked_n": int(sum(leaked)),
        "leaked_fraction": round(sum(leaked) / len(items), 4),
        "unseen": {"n": len(un_lab), "f1": round(f1_un, 4),
                   "precision": round(p_un, 4), "recall": round(r_un, 4)},
        "per_item": [{"idx": it.idx, "label": it.label, "pred": int(p),
                      "leaked": bool(k), "cve": it.cve}
                     for it, p, k in zip(items, preds, leaked)],
        "deterministic": True,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"overall f1={f1_all:.4f} (n={len(items)})  "
          f"leaked={sum(leaked)}/{len(items)}  "
          f"unseen f1={f1_un:.4f} (n={len(un_lab)})")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
