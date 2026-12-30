"""
Lazily import dataset modules on demand to avoid loading heavy optional dependencies
(e.g., scipy and transformers) during package import.
"""
# pylint: disable=undefined-all-variable

from __future__ import annotations

from importlib import import_module

__all__ = [
    "ReGVD",
    "Devign_Partial",
    "CodeXGLUE",
    "DWK_Dataset",
    "IVDetectDataset",
    "LineVul",
    "VDdata",
    "vdet_data",
    "TrVDDataset",
    "CocaJSONL",
    "DCKMBinaryDataset",
]


_DATASET_ATTRS = {
    "ReGVD": ("vulcan.framework.datasets.regvd", "ReGVD"),
    "Devign_Partial": ("vulcan.framework.datasets.devign_partial", "Devign_Partial"),
    "CodeXGLUE": ("vulcan.framework.datasets.CodeXGLUE", "CodeXGLUE"),
    "DWK_Dataset": ("vulcan.framework.datasets.XFGDataset_build", "DWK_Dataset"),
    "IVDetectDataset": ("vulcan.framework.datasets.IVDetect.IVDetectDataset", "IVDetectDataset"),
    "LineVul": ("vulcan.framework.datasets.linevul", "LineVul"),
    "VDdata": ("vulcan.framework.datasets.vddata", "VDdata"),
    "vdet_data": ("vulcan.framework.datasets.vdet_data", "vdet_data"),
    "TrVDDataset": ("vulcan.framework.datasets.trvd_dataset", "TrVDDataset"),
    "CocaJSONL": ("vulcan.framework.datasets.coca_jsonl", "CocaJSONL"),
    "DCKMBinaryDataset": ("vulcan.framework.datasets.dckm_binary", "DCKMBinaryDataset"),
}


def __getattr__(name: str):
    if name not in _DATASET_ATTRS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, cls_name = _DATASET_ATTRS[name]
    module = import_module(module_name)
    return getattr(module, cls_name)
