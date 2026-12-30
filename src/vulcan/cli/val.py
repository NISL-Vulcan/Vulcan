import torch
import argparse
import yaml
from pathlib import Path
from tqdm import tqdm
from tabulate import tabulate
from torch.utils.data import DataLoader

from vulcan.framework.metrics import Metrics
from vulcan.framework.utils.utils import setup_cudnn
from vulcan.framework.dataset import get_dataset
from vulcan.framework.model import get_model


def convert_output(pred):
    # Convert 1D prediction to 2D probabilities.
    return torch.stack([1 - pred, pred], dim=1)


@torch.no_grad()
def evaluate(model, dataloader, device, return_details=False, amp_dtype=None):
    """Evaluate on a loader. Works for the historical batch_size=1 loaders and
    for batched sequence loaders (EVAL.BATCH_SIZE > 1).

    With ``return_details=True`` a tenth element is returned: a dict with the
    per-sample hard predictions, positive-class scores and targets, in loader
    order (val/test loaders are never shuffled), for prediction dumps.
    ``amp_dtype`` optionally runs inference under autocast on ``device``.
    """
    print('Evaluating...')
    model.eval()
    metrics = Metrics(dataloader.dataset.n_classes, device)
    for input_x, labels in tqdm(dataloader):
        try:
            input_x = input_x.to(device)
        except AttributeError:
            pass
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                preds = model(input_x)
            preds = preds.float().to(device)
        else:
            preds = model(input_x).to(device)
        #preds = convert_output(preds)
        if torch.is_tensor(labels):
            labels = labels.reshape(-1)
        else:
            labels = torch.tensor([labels])
        labels = labels.to(device)
        if preds.dim() == 1:
            preds = preds.unsqueeze(0)
        metrics.update(preds, labels)
    
    acc = metrics.compute_acc()
    print('acc: ',acc)
    f1 = metrics.compute_f1()
    print('f1: ',f1)
    rec = metrics.compute_rec()
    print('rec: ',rec)
    prec = metrics.compute_prec()
    print('prec: ',prec)
    roc_auc = metrics.compute_roc_auc()
    print('roc_auc: ',roc_auc)
    pr_auc = metrics.compute_pr_auc()
    print('pr_auc: ',pr_auc)
    f1_pos = metrics.compute_f1_pos()
    rec_pos = metrics.compute_rec_pos()
    prec_pos = metrics.compute_prec_pos()
    print('f1_pos: ',f1_pos)

    if return_details:
        details = {
            'preds': [int(p) for p in metrics.all_preds],
            'scores': [float(s) for s in metrics.all_scores],
            'targets': [int(t) for t in metrics.all_targets],
        }
        return acc, f1, rec, prec, roc_auc, pr_auc, f1_pos, rec_pos, prec_pos, details
    return acc, f1, rec, prec, roc_auc, pr_auc, f1_pos, rec_pos, prec_pos


def main(cfg):
    """Main validation logic."""
    device = torch.device(cfg['DEVICE'])

    eval_cfg = cfg['EVAL']
    valset = get_dataset(cfg, 'val')
    dataloader = DataLoader(valset, 1, num_workers=1, pin_memory=True)

    model_path = Path(eval_cfg['MODEL_PATH'])
    if not model_path.exists():
        model_path = Path(cfg['SAVE_DIR']) / f"{cfg['MODEL']['NAME']}_{cfg['MODEL']['BACKBONE']}_{cfg['DATASET']['NAME']}.pth"
    print(f"Evaluating {model_path}...")

    model_cfg = cfg['MODEL']
    model = get_model(model_cfg)
    model.load_state_dict(torch.load(str(model_path), map_location='cpu'))
    model = model.to(device)

    acc, f1, rec, prec, roc_auc, pr_auc, f1_pos, rec_pos, prec_pos = evaluate(model, dataloader, device)
    if hasattr(valset, 'CLASSES'):
        classes=list(valset.CLASSES)
    else:
        classes=[str(i) for i in range(valset.n_classes)]

    table = {
        'Class': classes + ['Mean'],
        'F1': [f1,f1],
        'Acc': [acc,acc],
        'Rec': [rec,rec],
        'Prec': [prec,prec],
        'roc_auc': [roc_auc,roc_auc],
        'pr_auc': [pr_auc,pr_auc]
    }
    print(tabulate(table, headers='keys'))


def cli_main():
    """CLI entrypoint: parse config and run validation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='configs/custom.yaml')
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    setup_cudnn()
    main(cfg)


if __name__ == "__main__":
    cli_main()

