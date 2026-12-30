"""Dataset adapter for the original DCKM binary data format.

Expected files under ``root/<dataset_name>/``:
- ``binaries-<arch-os>.data``
- ``labels-<arch-os>.data``

Each binary file contains function instructions separated by ``-----``.
Each label file contains 0/1 labels (space separated) for functions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _select_arch_os(data_size: str) -> list[str]:
    if data_size == "windows_only":
        return ["32-windows", "64-windows"]
    if data_size == "linux_only":
        return ["32-linux", "64-linux"]
    return ["32-windows", "64-windows", "32-linux", "64-linux"]


def _opcode_to_bucket(opcode: str) -> int:
    token = opcode.strip()
    try:
        value = int(token)
    except ValueError:
        value = abs(hash(token))
    return value % 256


def _instruction_to_features(line: str) -> tuple[int, list[int]] | None:
    raw = line.strip()
    if not raw or raw == "-----":
        return None
    parts = raw.split("|")
    if len(parts) < 2:
        return None
    opcode_text = " ".join(parts[:-1]).strip()
    assembly_text = parts[-1].strip()
    assembly_values: list[int] = []
    for tok in assembly_text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = int(tok)
        except ValueError:
            continue
        if 0 <= v <= 255:
            assembly_values.append(v)
    return _opcode_to_bucket(opcode_text), assembly_values


def _parse_functions(raw_lines: Iterable[str], max_length: int) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    opcode_features: list[np.ndarray] = []
    assembly_features: list[np.ndarray] = []
    seq_lengths: list[int] = []

    opcode_mat = np.zeros((max_length, 256), dtype=np.float32)
    assembly_mat = np.zeros((max_length, 256), dtype=np.float32)
    cursor = 0
    seen_any = False

    def flush_one():
        nonlocal opcode_mat, assembly_mat, cursor, seen_any
        if not seen_any:
            return
        opcode_features.append(opcode_mat)
        assembly_features.append(assembly_mat)
        seq_lengths.append(max(cursor, 1))
        opcode_mat = np.zeros((max_length, 256), dtype=np.float32)
        assembly_mat = np.zeros((max_length, 256), dtype=np.float32)
        cursor = 0
        seen_any = False

    for line in raw_lines:
        if line.strip() == "-----":
            flush_one()
            continue

        parsed = _instruction_to_features(line)
        if parsed is None:
            continue
        seen_any = True
        opcode_bucket, assembly_values = parsed
        if cursor < max_length:
            opcode_mat[cursor, opcode_bucket] = 1.0
            for v in assembly_values:
                assembly_mat[cursor, v] += 1.0
            cursor += 1

    flush_one()
    return opcode_features, assembly_features, seq_lengths


def _make_ndss18_imbalanced(
    opcode: np.ndarray,
    assembly: np.ndarray,
    seq_len: np.ndarray,
    labels: np.ndarray,
    ratio: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Downsample vulnerable samples to mimic original DCKM NDSS18 setting.

    The original implementation keeps all non-vulnerable samples and downsamples
    vulnerable ones toward roughly ``vul:non_vul = ratio:1``.
    """
    if ratio <= 0:
        return opcode, assembly, seq_len, labels

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return opcode, assembly, seq_len, labels

    target_pos = int(len(neg_idx) * ratio)
    target_pos = max(1, min(target_pos, len(pos_idx)))

    if target_pos >= len(pos_idx):
        return opcode, assembly, seq_len, labels

    rng = np.random.default_rng(random_seed)
    keep_pos = rng.choice(pos_idx, size=target_pos, replace=False)
    keep_idx = np.concatenate([neg_idx, keep_pos]).astype(np.int64)
    rng.shuffle(keep_idx)
    return opcode[keep_idx], assembly[keep_idx], seq_len[keep_idx], labels[keep_idx]


def _split_indices(labels: np.ndarray, random_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_seed)
    train_idx, val_idx, test_idx = [], [], []

    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        if n <= 1:
            train_idx.extend(idx.tolist())
            continue
        if n == 2:
            train_idx.append(int(idx[0]))
            val_idx.append(int(idx[1]))
            continue
        if n == 3:
            train_idx.extend(idx[:2].tolist())
            test_idx.append(int(idx[2]))
            continue

        n_test = max(1, int(round(0.1 * n)))
        n_val = max(1, int(round(0.1 * n)))
        if n_test + n_val >= n:
            n_val = max(1, n - n_test - 1)
        test_slice = idx[:n_test]
        val_slice = idx[n_test : n_test + n_val]
        train_slice = idx[n_test + n_val :]
        train_idx.extend(train_slice.tolist())
        val_idx.extend(val_slice.tolist())
        test_idx.extend(test_slice.tolist())

    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
    )


class DCKMBinaryDataset(Dataset):
    """PyTorch dataset for DCKM binary vulnerability data."""

    def __init__(self, root: str, split: str, preprocess_format=None, args=None):
        super().__init__()
        assert split in {"train", "val", "test"}
        self.n_classes = 2

        args = args or {}
        dataset_name = args.get("dataset_name", "6_projects")
        data_size = args.get("data_size", "full_dataset")
        max_length = int(args.get("max_length", 300))
        random_seed = int(args.get("random_seed", 6789))
        # Keep default behavior aligned with the original DCKM code for NDSS18.
        default_imbalance = dataset_name == "NDSS18"
        make_it_imbalanced = _to_bool(args.get("make_it_imbalanced", default_imbalance))
        imbalanced_ratio = float(args.get("imbalanced_ratio", 1.0 / 50.0))

        dataset_root = Path(root) / dataset_name
        if not dataset_root.exists():
            raise FileNotFoundError(f"DCKM dataset root does not exist: {dataset_root}")

        raw_lines: list[str] = []
        labels: list[int] = []
        for arch_os in _select_arch_os(data_size):
            binary_path = dataset_root / f"binaries-{arch_os}.data"
            label_path = dataset_root / f"labels-{arch_os}.data"
            if not binary_path.exists() or not label_path.exists():
                raise FileNotFoundError(f"Missing DCKM data files for {arch_os} under {dataset_root}")
            raw_lines.extend(binary_path.read_text(encoding="utf-8").splitlines())
            label_values = label_path.read_text(encoding="utf-8").split()
            labels.extend(int(x) for x in label_values)

        opcode_features, assembly_features, seq_lengths = _parse_functions(raw_lines, max_length=max_length)
        n = min(len(labels), len(opcode_features), len(assembly_features), len(seq_lengths))
        if n == 0:
            raise ValueError("DCKM dataset contains no valid samples after parsing.")

        self.opcode = np.stack(opcode_features[:n], axis=0)
        self.assembly = np.stack(assembly_features[:n], axis=0)
        self.seq_len = np.asarray(seq_lengths[:n], dtype=np.int64)
        self.labels = np.asarray(labels[:n], dtype=np.int64)

        if dataset_name == "NDSS18" and make_it_imbalanced:
            self.opcode, self.assembly, self.seq_len, self.labels = _make_ndss18_imbalanced(
                self.opcode,
                self.assembly,
                self.seq_len,
                self.labels,
                ratio=imbalanced_ratio,
                random_seed=random_seed,
            )
            if len(self.labels) == 0:
                raise ValueError("NDSS18 imbalance sampling removed all samples.")

        train_idx, val_idx, test_idx = _split_indices(self.labels, random_seed=random_seed)
        split_map = {
            "train": train_idx if len(train_idx) > 0 else np.arange(n),
            "val": val_idx if len(val_idx) > 0 else np.arange(n),
            "test": test_idx if len(test_idx) > 0 else np.arange(n),
        }
        self.indices = split_map[split]
        self.preprocess = preprocess_format

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int):
        i = int(self.indices[index])
        input_x = (
            torch.from_numpy(self.opcode[i]),
            torch.from_numpy(self.assembly[i]),
            torch.tensor(self.seq_len[i], dtype=torch.long),
        )
        label = torch.tensor(int(self.labels[i]), dtype=torch.long)
        if self.preprocess is not None:
            input_x, label = self.preprocess(input_x, label)
        return input_x, label
