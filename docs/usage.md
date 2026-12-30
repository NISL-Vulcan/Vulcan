## Usage Guide (Based on the `src/vulcan` Layout)

### 1. Environment Setup

Run the following commands in the project root:

```bash
cd Vulcan

# Recommended: install from pyproject.toml (standard for `src/` layout)
python -m pip install -e .

# Optional: development/test dependencies
python -m pip install -e ".[dev]"
```

### 2. Training and Validation

```bash
# Training
vulcan-train --cfg configs/bigvul_linevul.yaml

# Validation
vulcan-val --cfg configs/bigvul_linevul.yaml

# benchmark
vulcan-benchmark --cfg configs/bigvul_linevul.yaml
```

The corresponding Python entry points are:

```python
from vulcan.cli.train import cli_main as train_cli
from vulcan.cli.val import cli_main as val_cli
from vulcan.cli.benchmark import cli_main as benchmark_cli
```

For more structural details, see `docs/architecture.md`.

