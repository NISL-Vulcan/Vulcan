import torch
from torch import nn, Tensor
from torch.nn import functional as F

__all__ = ['BCEWithLogitsLoss','BinaryCrossEntropy','CrossEntropy','WeightedCrossEntropy', 'MSELoss', 'BCELoss', 'NLLLoss', 'KLDivLoss', 'HingeLoss', 'SmoothL1Loss']

class BCEWithLogitsLoss(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
       return torch.nn.BCEWithLogitsLoss()(input, target.float())

class BinaryCrossEntropy(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
        return F.binary_cross_entropy(input, target)

class CrossEntropy(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
        return F.cross_entropy(input, target)

class WeightedCrossEntropy(nn.Module):
    """Class-weighted cross-entropy for imbalanced training.

    ``weight`` is a per-class tensor; under heavy imbalance it counteracts the
    "collapse to majority class" failure (loss stuck at ln(2)) so the
    collapse curve reflects the data, not an un-tuned optimizer.
    """
    def __init__(self, weight: Tensor = None):
        super().__init__()
        self.weight = weight

    def forward(self, input: Tensor, target: Tensor):
        w = self.weight.to(input.device) if self.weight is not None else None
        return F.cross_entropy(input, target, weight=w)

class MSELoss(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
        return F.mse_loss(input, target)


class BCELoss(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
        return F.binary_cross_entropy_with_logits(input, target)


class NLLLoss(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
        return F.nll_loss(input, target)


class KLDivLoss(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
        return F.kl_div(input, target)


class HingeLoss(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
        return F.hinge_embedding_loss(input, target)


class SmoothL1Loss(nn.Module):
    def forward(self, input: Tensor, target: Tensor):
        return F.smooth_l1_loss(input, target)


def get_loss(loss_fn_name: str = 'CrossEntropy', weight=None):
    assert loss_fn_name in __all__, f"Unavailable loss function name >> {loss_fn_name}.\nAvailable loss functions: {__all__}"
    if loss_fn_name == 'WeightedCrossEntropy':
        return WeightedCrossEntropy(weight=weight)
    return eval(loss_fn_name)()#return torch.nn.CrossEntropyLoss()
