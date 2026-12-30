#!/usr/bin/env python3
"""Run the official PrimeVul script (DLVulDet/PrimeVul os_expr/run_ft.py) unmodified on a
current transformers release.

1. transformers removed its long-deprecated ``AdamW`` (still imported by run_ft.py). The
   script builds it as ``AdamW(groups, lr=..., eps=...)`` with an explicit weight decay per
   parameter group; ``torch.optim.AdamW`` implements the same decoupled-weight-decay Adam
   update with bias correction, so it is provided under the old name. (The lazy top-level
   module is replaced in sys.modules on the first submodule import, so a submodule is
   imported before patching.)
2. With PV_TF32=1, float32 matrix multiplies use TF32 tensor cores, the PyTorch default on
   Ampere GPUs up to 1.11 (1.12 turned it off). Off by default.
Nothing else changes.

Usage (from os_expr/):  python run_ft_compat.py run_ft.py <official arguments...>
"""
import os
import runpy
import sys

import torch
import transformers.models.roberta.modeling_roberta  # noqa: F401  (materializes the lazy module)

sys.modules["transformers"].AdamW = torch.optim.AdamW
if os.environ.get("PV_TF32") == "1":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
