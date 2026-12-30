# Experiment manifests

`scripts/experiments/run_queue.py` runs a manifest: one JSON job per line, with its base configuration, dataset arguments, seed, and overrides (`cfg_set`). `${DATA}` is replaced by `--data`.

| Manifest | Jobs | Content |
|---|---|---|
| `corrected_rerun.jsonl` | 724 | LineVul and ReGVD experiments: training ratio (with and without class weights, at natural and fixed size), negative-sample source, label sets, splits, duplicate removal, backbones, transfer, and the stepwise settings ablation |
| `balanced_only.jsonl` | 5 | LineVul with its published settings, changed only to balanced classes |
| `ratio_loss_settings.jsonl` | 306 | Ratio, loss, and settings ablation as first registered. Its Big-Vul `e1` jobs for seeds 3407, 1234, and 2025 complete the fixed-size sweep of `corrected_rerun.jsonl` |

Job ids match the run records in the replication package.

Base configurations: `linevul.yaml` (batch 32, 5 epochs, bf16), `linevul_b96.yaml` (batch 96, 8 epochs, fp16), and `regvd.yaml`.

Options of the LineVul loader used here: `neg_cap` draws a fixed number of negatives from the eligible pool, and `train_total` draws exactly that many training functions at the ratio `ppns`. `TRAIN.GRAD_CLIP` clips the gradient norm. All three are off when absent.

## Preparing the data

```bash
python scripts/land_datasets.py --out data/datasets          # Big-Vul and Devign
# place the official PrimeVul release in data/primevul_raw/
python scripts/experiments/prepare_data.py --data data
python scripts/experiments/prepare_extra_splits.py --data data
python scripts/experiments/run_queue.py --manifest configs/experiments/corrected_rerun.jsonl \
    --data data --out output/runs --device cuda --gpus 0 --per-gpu 1
```

The five jobs trained on `bigvul_lq/train_cl.parquet` (confident learning) need the out-of-fold scores of the `lqcv` jobs. Run the queue with `--groups lqcv` first, then `prepare_extra_splits.py --data data --build-cl --runs output/runs`.
