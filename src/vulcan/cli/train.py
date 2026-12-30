import torch
import argparse
import yaml
import time
import json
import multiprocessing as mp
from tabulate import tabulate
from tqdm import tqdm
from torch.utils.data import DataLoader

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, RandomSampler
from torch import distributed as dist

from vulcan.framework.model import get_model
from vulcan.framework.dataset import get_dataset, get_dataloader
from vulcan.framework.losses import get_loss
from vulcan.framework.schedulers import get_scheduler
from vulcan.framework.optimizers import get_optimizer
from vulcan.framework.utils.utils import fix_seeds, setup_cudnn, cleanup_ddp, setup_ddp, DEFAULT_SEED
from vulcan.cli.val import evaluate

from collections import OrderedDict


def ordered_load(stream, Loader=yaml.SafeLoader, object_pairs_hook=OrderedDict):
    class OrderedLoader(Loader):
        pass
    def construct_mapping(loader, node):
        loader.flatten_mapping(node)
        return object_pairs_hook(loader.construct_pairs(node))
    OrderedLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        construct_mapping)
    return yaml.load(stream, OrderedLoader)


def _dump_predictions(path: Path, dataset, details: dict) -> None:
    """Write one JSON line per scored sample: source-file row, label, hard
    prediction, positive-class score, plus any identity metadata the dataset
    carries (commit_id / CVE / idx / func_hash), so function-level predictions
    can be aggregated to vulnerability level offline."""
    rows = getattr(dataset, 'row_ids', None)
    meta = getattr(dataset, 'meta', None)
    n = len(details['preds'])
    with open(path, 'w') as fp:
        for i in range(n):
            rec = {'i': i,
                   'row': int(rows[i]) if rows is not None and i < len(rows) else None,
                   'label': details['targets'][i],
                   'pred': details['preds'][i],
                   'score': round(details['scores'][i], 6)}
            if meta is not None and i < len(meta):
                rec.update(meta[i])
            fp.write(json.dumps(rec) + '\n')
    print(f"[train] wrote {n} predictions -> {path}")


def main(cfg, gpu, save_dir: Path):
    """Core training logic shared by CLI and other callers."""
    start = time.time()
    best_Acc = 0.0
    best_metrics = {}

    # Async-dataloader toggle. NUM_WORKERS=0 disables the async loader (the
    # ablation "off" arm); default keeps the previous behavior (all cores).
    num_workers = cfg['TRAIN'].get('NUM_WORKERS', mp.cpu_count())
    device = torch.device(cfg['DEVICE'])
    train_cfg, eval_cfg = cfg['TRAIN'], cfg['EVAL']
    dataset_cfg, model_cfg = cfg['DATASET'], cfg['MODEL']
    loss_cfg, optim_cfg, sched_cfg = cfg['LOSS'], cfg['OPTIMIZER'], cfg['SCHEDULER']
    epochs, lr = train_cfg['EPOCHS'], optim_cfg['LR']
    
    trainset = get_dataset(cfg , 'train')
    valset = get_dataset(cfg , 'val')

    model = get_model(model_cfg)
    print(model)
    model = model.to(device)

    # Independent performance toggles so the 4 techniques can be ablated
    # in isolation. All default off/safe so
    # existing runs are unchanged.
    from vulcan.framework.utils.ips_meter import maybe_compile, enable_gradient_checkpointing
    if train_cfg.get('USE_GRAD_CHECKPOINT', False):
        model = enable_gradient_checkpointing(model, True)
        print("[perf] gradient checkpointing enabled")
    if train_cfg.get('USE_COMPILE', False):
        model = maybe_compile(model, True)
        print("[perf] torch.compile enabled")

    # TF32 toggle. On Ampere+ (incl. RTX 5090) TF32 matmul/cuDNN
    # is a near-free throughput win independent of AMP; default off so existing
    # runs and the original ablation are unchanged.
    if train_cfg.get('USE_TF32', False):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("[perf] TF32 matmul/cuDNN enabled")

    if train_cfg['DDP']:
        sampler = DistributedSampler(trainset, dist.get_world_size(), dist.get_rank(), shuffle=True)
        model = DDP(model, device_ids=[gpu])
    else:
        sampler = RandomSampler(trainset)
    
    # Data-pipeline accelerators, toggled from TRAIN config so the
    # ablation driver can isolate them (all default off = previous behavior).
    dl_kw = dict(
        pin_memory=train_cfg.get('PIN_MEMORY', False),
        persistent_workers=train_cfg.get('PERSISTENT_WORKERS', False),
        prefetch_factor=train_cfg.get('PREFETCH_FACTOR', None),
    )
    trainloader = get_dataloader(dataset_cfg, 'train', trainset, batch_size=train_cfg['BATCH_SIZE'], num_workers=num_workers, sampler=sampler, **dl_kw)
    # Evaluation options (all off by default):
    #   EVAL.BATCH_SIZE   batched val/test inference for sequence models
    #   EVAL.TEST_AT_BEST select the epoch on validation macro-F1, then score the
    #                     test split with THAT epoch's weights (kept in memory, no
    #                     checkpoint on disk) and dump per-sample predictions.
    eval_bs = int(eval_cfg.get('BATCH_SIZE', 1) or 1)
    test_at_best = bool(eval_cfg.get('TEST_AT_BEST', False))
    valloader = get_dataloader(dataset_cfg, 'val', valset, batch_size=1, num_workers=1, eval_batch_size=eval_bs)
    best_state = None
    best_val_details = None
    val_history = []

    iters_per_epoch = len(trainset) // train_cfg['BATCH_SIZE']
    # Class-weighted loss for imbalanced training: when LOSS.NAME is
    # WeightedCrossEntropy (or LOSS.CLS_WEIGHTS is true) we derive inverse-
    # frequency class weights from the ACTUAL (post-PPNS) training labels, so the
    # model isn't pushed into the majority-class collapse (loss stuck at ln2).
    cls_weight = None
    if loss_cfg['NAME'] == 'WeightedCrossEntropy' or loss_cfg.get('CLS_WEIGHTS', False):
        try:
            labels = [int(trainset[i][1]) for i in range(len(trainset))] \
                if not hasattr(trainset, 'dataset') else \
                trainset.dataset['target'].astype(int).tolist()
            import numpy as _np
            cnt = _np.bincount(_np.asarray(labels), minlength=2).astype(float)
            inv = cnt.sum() / (2.0 * _np.maximum(cnt, 1.0))   # inverse-frequency
            cls_weight = torch.tensor(inv, dtype=torch.float32)
            print(f"[loss] class counts={cnt.tolist()} -> weights={inv.tolist()}")
        except Exception as e:
            print(f"[loss] could not derive class weights ({e}); unweighted")
    loss_name = 'WeightedCrossEntropy' if cls_weight is not None else loss_cfg['NAME']
    loss_fn = get_loss(loss_name, weight=cls_weight)
    print('loss func: '+ str(loss_fn))
    optimizer = get_optimizer(model, optim_cfg['NAME'], lr, optim_cfg['WEIGHT_DECAY'],
                              fused=train_cfg.get('FUSED_OPTIMIZER', False))
    sched_extra = {k.lower(): v for k, v in sched_cfg.items() if k not in ('NAME', 'POWER', 'WARMUP', 'WARMUP_RATIO')}
    scheduler = get_scheduler(sched_cfg['NAME'], optimizer, epochs * iters_per_epoch, sched_cfg['POWER'], iters_per_epoch * sched_cfg['WARMUP'], sched_cfg['WARMUP_RATIO'], **sched_extra)
    # AMP dtype. Default fp16 (with GradScaler). BF16 autocast is
    # numerically more robust on Ampere+ and needs no loss scaling; enable via
    # TRAIN.AMP_DTYPE: bf16. Only active when AMP is on.
    amp_dtype = torch.float16
    if train_cfg['AMP'] and str(train_cfg.get('AMP_DTYPE', 'fp16')).lower() in ('bf16', 'bfloat16'):
        amp_dtype = torch.bfloat16
        print("[perf] AMP dtype = bfloat16 (no GradScaler)")
    # Loss scaling is only needed (and only supported here) for CUDA fp16. On
    # Apple-silicon MPS use AMP_DTYPE: bf16 (autocast, no scaler).
    use_scaler = train_cfg['AMP'] and amp_dtype == torch.float16 and device.type == 'cuda'
    scaler = GradScaler(enabled=use_scaler)
    eval_amp_dtype = amp_dtype if (train_cfg['AMP'] and eval_cfg.get('AMP', False)) else None
    writer = SummaryWriter(str(save_dir / 'logs'))

    # Accumulate real training throughput (samples processed / wall time
    # spent in the train loop), reported as IPS in metrics.json. This is true
    # training IPS, not the inference fps benchmark.py used to report.
    train_samples = 0
    train_seconds = 0.0

    for epoch in range(epochs):
        model.train()
        if train_cfg['DDP']:
            sampler.set_epoch(epoch)

        train_loss = 0.0
        epoch_t0 = time.time()
        pbar = tqdm(
            enumerate(trainloader),
            total=iters_per_epoch,
            desc=f"Epoch: [{epoch+1}/{epochs}] Iter: [{0}/{iters_per_epoch}] LR: {lr:.8f} Loss: {train_loss:.8f}",
        )
        for iter, data in pbar:
            (input_x, lbl) = data

            optimizer.zero_grad(set_to_none=True)
            try:
                input_x = input_x.to(device)
            except:
                pass
            lbl = lbl.to(device)

            # Device-generic autocast (CUDA as before; also MPS on Apple silicon).
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=bool(train_cfg['AMP'])):
                logits = model(input_x)
                loss = loss_fn(logits.float() if device.type != 'cuda' else logits, lbl)

            scaler.scale(loss).backward()
            if train_cfg.get('GRAD_CLIP'):  # clip the unscaled gradient norm
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg['GRAD_CLIP']))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            lr = scheduler.get_lr()
            lr = sum(lr) / len(lr)
            train_loss += loss.item()

            pbar.set_description(
                f"Epoch: [{epoch+1}/{epochs}] Iter: [{iter+1}/{iters_per_epoch}] LR: {lr:.8f} Loss: {train_loss / (iter+1):.8f}"
            )
        
        train_loss /= iter + 1
        # accumulate throughput over the iters actually run this epoch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_seconds += time.time() - epoch_t0
        train_samples += (iter + 1) * train_cfg['BATCH_SIZE']
        writer.add_scalar('train/loss', train_loss, epoch)
        torch.cuda.empty_cache()

        if (epoch + 1) % train_cfg['EVAL_INTERVAL'] == 0 or (epoch + 1) == epochs:
            print('eval_interval:')
            out = evaluate(model, valloader, device, return_details=test_at_best,
                           amp_dtype=eval_amp_dtype)
            acc, f1, rec, prec, roc_auc, pr_auc, f1_pos, rec_pos, prec_pos = out[:9]
            writer.add_scalar('val/acc', acc, epoch)
            writer.add_scalar('val/f1', f1, epoch)
            val_history.append({'epoch': int(epoch), 'acc': float(acc), 'f1': float(f1),
                                'f1_pos': float(f1_pos), 'roc_auc': float(roc_auc),
                                'pr_auc': float(pr_auc), 'train_loss': float(train_loss)})
            if test_at_best and f1 > best_metrics.get('f1', -1.0):
                core = model.module if train_cfg['DDP'] else model
                best_state = {k: v.detach().to('cpu', copy=True) for k, v in core.state_dict().items()}
                best_val_details = out[9]
            if acc > best_Acc:
                best_Acc = acc
                # Sweeps only need metrics.json; saving a ~950MB checkpoint per
                # run fills the disk. Default OFF; set TRAIN.SAVE_CKPT: true to keep.
                if train_cfg.get('SAVE_CKPT', False):
                    torch.save(
                        model.module.state_dict() if train_cfg['DDP'] else model.state_dict(),
                        save_dir / f"{model_cfg['NAME']}_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}.pth",
                    )
            # Track the best F1 across epochs (the ratio-sweep metric).
            if f1 > best_metrics.get('f1', -1.0):
                best_metrics = {
                    'acc': float(acc), 'f1': float(f1), 'recall': float(rec),
                    'precision': float(prec), 'roc_auc': float(roc_auc),
                    'pr_auc': float(pr_auc), 'epoch': int(epoch),
                    # positive-(vulnerable-)class metrics for RQ1 same-convention TOST
                    'f1_pos': float(f1_pos), 'recall_pos': float(rec_pos),
                    'precision_pos': float(prec_pos),
                }
            print(f"Current Accuracy: {acc} Best Accuracy: {best_Acc}")

    writer.close()
    pbar.close()
    end = time.gmtime(time.time() - start)
    table = [
        ['Best Acc', f"{best_Acc:.2f}"],
        ['Best F1', f"{best_metrics.get('f1', 0.0):.4f}"],
        ['Total Training Time', time.strftime("%H:%M:%S", end)]
    ]
    print(tabulate(table, numalign='right'))

    # Note: the loop above only evaluates on the VAL split. For
    # cross-dataset transfer (train A / test B) the target-dataset metrics
    # live in test_data_file, which was never loaded — so "transfer" numbers were
    # actually in-distribution val metrics. When a distinct test split is
    # configured, evaluate on it and report test_* as the authoritative metrics.
    test_metrics = {}
    ds_args_early = (dataset_cfg.get('PARAMS') or {}).get('args', {}) or {}
    test_file = ds_args_early.get('test_data_file')
    eval_file = ds_args_early.get('eval_data_file')
    if test_file and test_file != eval_file:
        try:
            testset = get_dataset(cfg, 'test')
            testloader = get_dataloader(dataset_cfg, 'val', testset, batch_size=1, num_workers=1,
                                        eval_batch_size=eval_bs)
            selected = 'last_epoch'
            if test_at_best and best_state is not None:
                core = model.module if train_cfg['DDP'] else model
                core.load_state_dict(best_state)
                selected = 'best_val_f1_epoch'
            out = evaluate(model, testloader, device, return_details=test_at_best,
                           amp_dtype=eval_amp_dtype)
            t_acc, t_f1, t_rec, t_prec, t_roc, t_pr, t_f1_pos, t_rec_pos, t_prec_pos = out[:9]
            test_metrics = {'test_acc': float(t_acc), 'test_f1': float(t_f1),
                            'test_recall': float(t_rec), 'test_precision': float(t_prec),
                            'test_roc_auc': float(t_roc), 'test_pr_auc': float(t_pr),
                            'test_f1_pos': float(t_f1_pos), 'test_recall_pos': float(t_rec_pos),
                            'test_precision_pos': float(t_prec_pos),
                            'test_file': test_file,
                            # which weights produced the test numbers (audit trail)
                            'test_model_selection': selected,
                            'test_selected_epoch': best_metrics.get('epoch') if selected != 'last_epoch' else int(epochs - 1)}
            print(f"[test] test-set eval ({selected}) on {test_file}: "
                  f"f1={t_f1:.4f} f1_pos={t_f1_pos:.4f} pr_auc={t_pr:.4f}")
            if test_at_best:
                _dump_predictions(save_dir / 'predictions_test.jsonl', testset, out[9])
                if best_val_details is not None:
                    _dump_predictions(save_dir / 'predictions_val.jsonl', valset, best_val_details)
                # EVAL.EXTRA_TEST_FILES: further test sets scored with the same
                # (best-validation) weights, e.g. PrimeVul's paired vulnerable/fixed
                # test set for pair-wise evaluation. One metrics block + one
                # prediction dump per file.
                extra = {}
                for path in eval_cfg.get('EXTRA_TEST_FILES', []) or []:
                    name = f"{Path(path).parent.name}_{Path(path).stem}"
                    try:
                        import copy as _copy
                        cfg_x = _copy.deepcopy(cfg)
                        cfg_x['DATASET']['PARAMS']['args']['test_data_file'] = path
                        xset = get_dataset(cfg_x, 'test')
                        xloader = get_dataloader(dataset_cfg, 'val', xset, batch_size=1,
                                                 num_workers=1, eval_batch_size=eval_bs)
                        xo = evaluate(model, xloader, device, return_details=True,
                                      amp_dtype=eval_amp_dtype)
                        extra[name] = {'file': path, 'acc': float(xo[0]), 'f1': float(xo[1]),
                                       'roc_auc': float(xo[4]), 'pr_auc': float(xo[5]),
                                       'f1_pos': float(xo[6]), 'recall_pos': float(xo[7]),
                                       'precision_pos': float(xo[8])}
                        _dump_predictions(save_dir / f'predictions_{name}.jsonl', xset, xo[9])
                    except Exception as e:  # noqa: BLE001
                        extra[name] = {'file': path, 'error': str(e)}
                        print(f"[extra-test] {path} failed: {e}")
                if extra:
                    test_metrics['extra_tests'] = extra
        except Exception as e:
            print(f"[transfer] test-set eval failed ({e}); reporting val metrics only")

    # Machine-readable result for the PPNS sweep driver to aggregate.
    ds_args = (dataset_cfg.get('PARAMS') or {}).get('args', {}) or {}
    model_args = (model_cfg.get('PARAMS') or {}).get('args', {}) or {}
    train_ips = (train_samples / train_seconds) if train_seconds > 0 else 0.0
    # Provenance: record EVERY experimental condition in the result JSON, not
    # just the directory name, so that backbone, loss, label-noise and split
    # conditions are self-evident from the file.
    backbone = (model_args.get('model_name_or_path')
                or model_args.get('config_name') or 'microsoft/codebert-base')
    conditions = {
        # which pre-trained encoder backbone (codebert vs graphcodebert)
        'backbone': backbone,
        'config_name': model_args.get('config_name'),
        # imbalance axis and how it was applied
        'ppns': ds_args.get('ppns'),
        'ppns_mode': ds_args.get('ppns_mode', 'downsample'),
        # negative-source axis
        'neg_source': ds_args.get('neg_source', 'all'),
        # label-noise axis: mode + rate, so symmetric vs structured is
        # unambiguous in the JSON (not inferred from the dir name)
        'noise_mode': ds_args.get('noise_mode'),
        'noise_rate': float(ds_args.get('noise_rate', 0.0) or 0.0),
        # loss / class-weighting (so "weighted vs unweighted" is self-evident)
        'loss': loss_name,
        'class_weighted': cls_weight is not None,
    }
    result = {
        'model': model_cfg['NAME'],
        'dataset': dataset_cfg['NAME'],
        'ppns': ds_args.get('ppns'),
        'neg_source': ds_args.get('neg_source'),
        'seed': cfg.get('SEED'),
        'deterministic': cfg.get('DETERMINISTIC', True),
        # full experimental-condition provenance (audit-friendly)
        'conditions': conditions,
        # True training throughput + which optimization toggles were on,
        # so a fair per-technique ablation is reconstructable from the runs.
        'train_ips': round(train_ips, 2),
        'perf_toggles': {
            'amp': bool(train_cfg.get('AMP', False)),
            'amp_dtype': str(train_cfg.get('AMP_DTYPE', 'fp16')) if train_cfg.get('AMP', False) else None,
            'compile': bool(train_cfg.get('USE_COMPILE', False)),
            'tf32': bool(train_cfg.get('USE_TF32', False)),
            'grad_checkpoint': bool(train_cfg.get('USE_GRAD_CHECKPOINT', False)),
            'pin_memory': bool(train_cfg.get('PIN_MEMORY', False)),
            'persistent_workers': bool(train_cfg.get('PERSISTENT_WORKERS', False)),
            'fused_optimizer': bool(train_cfg.get('FUSED_OPTIMIZER', False)),
            'attn_impl': (model_cfg.get('PARAMS') or {}).get('args', {}).get('attn_implementation'),
            'num_workers': num_workers,
        },
        **best_metrics,
        # per-epoch validation trajectory (lets later analyses apply a different
        # epoch budget or selection rule without retraining)
        'val_history': val_history,
        'device': str(device),
        'torch_version': torch.__version__,
        # transfer: authoritative target-dataset metrics when a distinct test
        # split is configured (empty dict otherwise, so in-distribution runs
        # are unaffected).
        **test_metrics,
    }
    with open(save_dir / 'metrics.json', 'w') as fp:
        json.dump(result, fp, indent=2)
    print(f"[train] wrote metrics -> {save_dir / 'metrics.json'}: {result}")


def cli_main():
    """CLI entrypoint: parse args and run training."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--cfg',
        type=str,
        default='configs/custom.yaml',
        help='Configuration file to use',
    )
    args = parser.parse_args()

    with open(args.cfg) as f:
        ordered_dict = ordered_load(f, yaml.SafeLoader)
        cfg = ordered_dict

    fix_seeds(cfg.get('SEED', DEFAULT_SEED))
    # Reproduction/RQ training is deterministic by default; a config may opt out
    # via DETERMINISTIC: false for a speed run.
    setup_cudnn(deterministic=cfg.get('DETERMINISTIC', True))
    gpu = setup_ddp()
    save_dir = Path(cfg['SAVE_DIR'])
    save_dir.mkdir(parents=True, exist_ok=True)
    main(cfg, gpu, save_dir)
    cleanup_ddp()


if __name__ == "__main__":
    cli_main()

