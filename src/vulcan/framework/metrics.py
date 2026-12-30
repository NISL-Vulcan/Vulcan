import torch
from torch import Tensor
from typing import Tuple,List
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score, average_precision_score

class Metrics:
    def __init__(self, num_classes: int, device) -> None:
        self.num_classes = num_classes
        self.hist = torch.zeros(num_classes, num_classes).to(device)
        self.all_preds = []
        self.all_targets = []
        # Positive-class scores (softmax prob of class 1) for threshold-free
        # metrics. ROC-AUC / PR-AUC require *scores*, not the argmax hard label;
        # feeding hard labels silently degrades ROC-AUC to balanced accuracy
        # (= macro-recall), which is the historical bug. Keep them separately so
        # acc/f1/recall/precision stay on the hard labels.
        self.all_scores = []

    def update(self, pred: Tensor, target: Tensor) -> None:
        # Softmax over logits -> P(class=1); robust to single-row (n_classes,)
        # tensors as well as the usual (N, n_classes).
        logits = pred if pred.dim() == 2 else pred.unsqueeze(0)
        probs = torch.softmax(logits.float(), dim=1)
        pos_score = probs[:, 1] if probs.size(1) > 1 else probs[:, 0]
        self.all_scores.extend(pos_score.detach().cpu().tolist())

        pred = pred.argmax(dim=-1)
        # torch.histc only supports float tensors; keep values unchanged and only cast dtype.
        combined = (target * self.num_classes + pred).float()
        self.hist += torch.histc(
            combined,
            bins=self.num_classes**2,
            min=0,
            max=self.num_classes**2 - 1,
        ).reshape(self.num_classes, self.num_classes)
        self.all_preds.extend(pred.tolist())
        self.all_targets.extend(target.tolist())

    def compute_acc(self):
        acc = sum([self.all_preds[i] == self.all_targets[i] for i in range(len(self.all_preds))]) / len(self.all_preds)
        return acc

    def compute_f1(self):
        f1 = f1_score(self.all_targets, self.all_preds, average='macro')
        return f1

    def compute_rec(self):
        rec = recall_score(self.all_targets, self.all_preds, average='macro')
        return rec

    def compute_prec(self):
        prec = precision_score(self.all_targets, self.all_preds, average='macro')
        return prec

    # Positive-(vulnerable-)class metrics (binary, pos_label=1). Used only for
    # the RQ1 same-convention TOST comparison against published anchors, whose
    # P/R/F1 are all defined on the vulnerable class. zero_division=0 keeps a
    # degenerate all-negative prediction from crashing (F1 -> 0 there).
    def compute_f1_pos(self):
        return f1_score(self.all_targets, self.all_preds, average='binary', pos_label=1, zero_division=0)

    def compute_rec_pos(self):
        return recall_score(self.all_targets, self.all_preds, average='binary', pos_label=1, zero_division=0)

    def compute_prec_pos(self):
        return precision_score(self.all_targets, self.all_preds, average='binary', pos_label=1, zero_division=0)

    def compute_roc_auc(self):
        # Use positive-class *scores* (not hard labels) so this is a real
        # threshold-free ROC-AUC. Fall back to hard labels only if scores were
        # never recorded (older callers), and never crash on single-class val.
        scores = self.all_scores if self.all_scores else self.all_preds
        try:
            return roc_auc_score(self.all_targets, scores)
        except ValueError:
            # If validation has only one class, sklearn raises; return 0.0 to keep flow running.
            return 0.0

    def compute_pr_auc(self):
        scores = self.all_scores if self.all_scores else self.all_preds
        try:
            return average_precision_score(self.all_targets, scores)
        except ValueError:
            return 0.0


    '''
    #keep = target != self.ignore_label
        #self.hist += torch.bincount(target[keep] * self.num_classes + pred[keep], minlength=self.num_classes**2).view(self.num_classes, self.num_classes)
    def compute_iou(self) -> Tuple[Tensor, Tensor]:
        ious = self.hist.diag() / (self.hist.sum(0) + self.hist.sum(1) - self.hist.diag())
        miou = ious[~ious.isnan()].mean().item()
        ious *= 100
        miou *= 100
        return ious.cpu().numpy().round(2).tolist(), round(miou, 2)

    def compute_f1(self) -> Tuple[Tensor, Tensor]:
        f1 = 2 * self.hist.diag() / (self.hist.sum(0) + self.hist.sum(1))
        mf1 = f1[~f1.isnan()].mean().item()
        f1 *= 100
        mf1 *= 100
        return f1.cpu().numpy().round(2).tolist(), round(mf1, 2)

    def compute_pixel_acc(self) -> Tuple[Tensor, Tensor]:
        acc = self.hist.diag() / self.hist.sum(1)
        macc = acc[~acc.isnan()].mean().item()
        acc *= 100
        macc *= 100
        return acc.cpu().numpy().round(2).tolist(), round(macc, 2)
    '''