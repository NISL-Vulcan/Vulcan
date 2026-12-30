from torch import nn
from torch.optim import AdamW, SGD, Adamax


def get_optimizer(model: nn.Module, optimizer: str, lr: float, weight_decay: float = 0.01,
                  fused: bool = False):
    wd_params, nwd_params = [], []
    for p in model.parameters():
        if p.dim() == 1:
            nwd_params.append(p)
        else:
            wd_params.append(p)

    params = [
        {"params": wd_params},
        {"params": nwd_params, "weight_decay": 0}
    ]

    if optimizer == 'adamw':
        # Fused AdamW fuses the per-parameter update into a single
        # CUDA kernel (fewer launches). Opt-in; falls back to the default impl if
        # the CUDA build does not support it.
        kw = {}
        if fused:
            try:
                return AdamW(params, lr, betas=(0.9, 0.999), eps=1e-8,
                             weight_decay=weight_decay, fused=True)
            except (RuntimeError, TypeError):
                print("[perf] fused AdamW unavailable; using default AdamW")
        return AdamW(params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay, **kw)
    if optimizer == 'adamax':
        return Adamax(params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    else:
        return SGD(params, lr, momentum=0.9, weight_decay=weight_decay)