import torch
import numpy as np
import random
import time
import os
import functools
from pathlib import Path
from torch.backends import cudnn
from torch import nn, Tensor
from torch.autograd import profiler
from typing import Union
from tabulate import tabulate
from .ddp import setup_ddp, cleanup_ddp, reduce_tensor


# Single source of truth for the experiment seed. Both train.py and
# benchmark.py import this so reproduction runs and benchmark runs share one
# seed instead of the old 123456-vs-3407 mismatch.
DEFAULT_SEED: int = 3407


def fix_seeds(seed: int = DEFAULT_SEED) -> None:
    """Seed every RNG that touches a Vulcan run.

    Beyond torch/numpy/random, we also set PYTHONHASHSEED so that hash-order of
    sets/dicts (which can leak into data ordering and dedup) is fixed. Call
    before any data loading or model construction.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def setup_cudnn(deterministic: bool = True) -> None:
    """Configure cuDNN for reproducibility (default) or speed.

    Reproduction/RQ experiments need bit-stable results across seeds, so the
    default is deterministic. Pass ``deterministic=False`` only for throughput
    benchmarking where the kernel autotuner (cudnn.benchmark) is wanted and
    run-to-run determinism is not being claimed.
    See https://pytorch.org/docs/stable/notes/randomness.html
    """
    if deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        # Force deterministic algorithms where available; warn_only avoids
        # hard-crashing on ops that have no deterministic implementation
        # (some GNN scatter ops), so a sweep never dies on a single kernel.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass

def time_sync() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()

def get_model_size(model: Union[nn.Module, torch.jit.ScriptModule]):
    tmp_model_path = Path('temp.p')
    if isinstance(model, torch.jit.ScriptModule):
        torch.jit.save(model, tmp_model_path)
    else:
        torch.save(model.state_dict(), tmp_model_path)
    size = tmp_model_path.stat().st_size
    os.remove(tmp_model_path)
    return size / 1e6   # in MB

@torch.no_grad()
def test_model_latency(model: nn.Module, inputs: torch.Tensor, use_cuda: bool = False) -> float:
    with profiler.profile(use_cuda=use_cuda) as prof:
        _ = model(inputs)
    return prof.self_cpu_time_total / 1000  # ms

def count_parameters(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6      # in M

'''
@torch.no_grad()

def throughput(dataloader, model: nn.Module, times: int = 30):
    model.eval()
    images, _  = next(iter(dataloader))
    images = images.cuda(non_blocking=True)
    B = images.shape[0]
    print(f"Throughput averaged with {times} times")
    start = time_sync()
    for _ in range(times):
        model(images)
    end = time_sync()

    print(f"Batch Size {B} throughput {times * B / (end - start)} images/s")
'''

def show_models():
    """Lazily import model modules only when listing models to avoid unnecessary dependencies."""
    from vulcan.framework import models
    model_names = models.__all__
    model_variants = [list(eval(f'models.{name.lower()}_settings').keys()) for name in model_names]

    print(tabulate({'Model Names': model_names, 'Model Variants': model_variants}, headers='keys'))


def timer(func):
    @functools.wraps(func)
    def wrapper_timer(*args, **kwargs):
        tic = time.perf_counter()
        value = func(*args, **kwargs)
        toc = time.perf_counter()
        elapsed_time = toc - tic
        print(f"Elapsed time: {elapsed_time * 1000:.2f}ms")
        return value
    return wrapper_timer