"""Training-throughput meter.

Times a real training iteration (forward, backward, optimizer step, and data
loading) and reports samples/second (IPS), unlike a forward-only fps benchmark.
The optimization techniques (AMP, torch.compile, gradient checkpointing, async
dataloader) can be toggled one at a time, so each can be measured in isolation.
"""
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class IPSResult:
    ips_mean: float          # samples/second, mean over timed steps
    ips_std: float
    n_steps: int
    batch_size: int
    seconds_per_step: float

    def __str__(self) -> str:
        return (f"IPS={self.ips_mean:.1f}±{self.ips_std:.1f} samples/s "
                f"({self.seconds_per_step*1000:.1f} ms/step, bs={self.batch_size})")


def measure_training_ips(
    model,
    dataloader,
    optimizer,
    loss_fn,
    device,
    n_warmup: int = 5,
    n_measure: int = 30,
    amp: bool = False,
) -> IPSResult:
    """Time real training iterations and return samples/second.

    Times the FULL step (data fetch + forward + backward + optimizer) so the
    number reflects end-to-end training throughput, not forward-only fps.
    Includes a CUDA sync per timed step so GPU time is actually captured.
    """
    import torch

    model.train()
    times = []
    batch_sizes = []
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    step = 0
    data_iter = iter(dataloader)
    target_steps = n_warmup + n_measure
    while step < target_steps:
        try:
            t0 = time.perf_counter()
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            continue

        inputs, labels = batch
        if hasattr(inputs, "to"):
            inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bs = labels.shape[0] if hasattr(labels, "shape") else len(labels)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            out = model(inputs)
            loss = loss_fn(out, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if step >= n_warmup:           # drop warmup steps
            times.append(dt)
            batch_sizes.append(bs)
        step += 1

    times = np.asarray(times)
    bs = int(np.mean(batch_sizes)) if batch_sizes else 0
    ips = np.asarray(batch_sizes) / times
    return IPSResult(
        ips_mean=float(ips.mean()),
        ips_std=float(ips.std()),
        n_steps=len(times),
        batch_size=bs,
        seconds_per_step=float(times.mean()),
    )


def maybe_compile(model, enable: bool):
    """torch.compile the model if requested and available (no-op otherwise)."""
    if not enable:
        return model
    try:
        import torch
        return torch.compile(model, mode="reduce-overhead")
    except Exception as e:  # noqa: BLE001
        print(f"[ips] torch.compile unavailable ({e}); running eager")
        return model


def enable_gradient_checkpointing(model, enable: bool):
    """Turn on HF-style gradient checkpointing if the model supports it."""
    if not enable:
        return model
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    elif hasattr(model, "encoder") and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable()
    else:
        print("[ips] model has no gradient_checkpointing_enable(); skipping")
    return model
