# Vulcan: Reproducible Learning-Based Vulnerability Detection

Vulcan is an extensible Python framework for controlled experiments in learning-based vulnerability detection. It integrates dataset management, program analysis, model training, and evaluation in one pipeline, so that experimental conditions can be varied one at a time: training class ratio, negative-sample source, data splits, label noise, leakage handling, and LLM decoding settings.

It is the experimental instrument behind the paper *What Are We Really Comparing? Reported Performance and Reproducibility in Vulnerability Detection from Deep Learning to LLM Agents* (under review). The section "Reproducing the Paper's Experiments" below maps each experiment to its driver script and configuration.

For Chinese introduction, see `README_CN.md`.

### Key Features

- **Unified data layer**: over two million curated function-level samples with filtering, deduplication, leakage auditing, and split generation.
- **Model library**: more than 20 implemented deep-learning architectures and reimplementations of published detectors under standardized training and evaluation.
- **LLM/agentic support**: an OpenAI-compatible interface for served models and published agents, with a distributional reproducibility protocol (instability rate, bootstrap CIs, permutation MMD).
- **Statistical tooling**: BCa bootstrap, TOST equivalence against pre-registered published scores, Wilcoxon and McNemar tests.
- **Explainability pipeline**: Coca-style dual-view explanation (PN/PS/FNS) with CLI execution and JSON output.

### Quick Start
Follow the steps below to install the framework and run a first experiment.
#### Required environment
- Python 3.10 or 3.11
- Linux, Windows, or macOS
- PyTorch with CUDA, installed from the official index before this package;
  the torch build has to match the GPU. The paper's experiments used PyTorch 2.7
  with CUDA 12.8 on RTX 5090 cards, and PyTorch 2.0.1 with CUDA 11.8 for the
  earlier reproduction study.


#### Conda Installation
Conda is recommended so that Python, PyTorch, and CUDA come from one place; `vulcan.yaml` captures the environment used for the paper's experiments. Install PyTorch first so the build matches the GPU, then this package. DGL is not on PyPI and comes from its own wheel index.

Core installation pulls the training and analysis stack. Two extras are optional: `llm` for the LLM and agentic detectors, and `graphs` for the ProGraML and python-graphs backends.

**Option 1: Create environment from vulcan.yaml (recommended)**
```bash
git clone https://github.com/NISL-Vulcan/Vulcan.git
cd Vulcan
conda env create -f vulcan.yaml -n vulcan
conda activate vulcan
# DGL 1.1.3 is not on PyPI; install from official wheels
pip install dgl -f https://data.dgl.ai/wheels/repo.html
pip install -e .
# optional extras
pip install -e ".[llm]"      # LLM/agentic reproducibility studies
pip install -e ".[graphs]"   # ProGraML / python-graphs representations
```

**Option 2: Create only a Python 3.10 environment, then install**
```bash
conda create -n vulcan python=3.10 -y
conda activate vulcan
cd Vulcan
pip install dgl -f https://data.dgl.ai/wheels/repo.html
pip install -e .
```

#### Direct Installation
Type the following commands in your Shell
```
git clone https://github.com/NISL-Vulcan/Vulcan.git
cd Vulcan && chmod +x ./install.sh
./install.sh
```
### Usage Example
This framework is primarily used through configuration files written in YAML syntax. 

These configuration files contain information about the model, dataset, metrics , preprocessing, as well as configurations required for training, validation, and inference. 

You can conveniently utilize it through **Jupyter Notebook** or opt for a **command-line** method.

We've already included several notebook files in the 'notebooks' directory for your reference. 
You're welcome to delve deeper into them.

#### Jupyter Notebook
Navigate to the 'notebooks' directory and use Jupyter in the way you're accustomed to.

#### Command-Line (based on the `src/vulcan` layout)
We take the ReGVD method paired with the REVEAL dataset as an example.

```bash
# Recommended installation (using pyproject.toml)
pip install -e .

# Training
vulcan-train --cfg configs/bigvul_linevul.yaml

# Validation
vulcan-val --cfg configs/bigvul_linevul.yaml

# Explanation (model scoring mode)
vulcan-explain --cfg configs/bigvul_linevul.yaml --split val --ckpt /path/to/model.pth
```

The console scripts above are the entrypoints for the `src/` layout; the wrapper scripts under `tools/` remain available for existing workflows.

```bash
vulcan-train --cfg configs/bigvul_linevul.yaml
vulcan-val --cfg configs/bigvul_linevul.yaml
```

For DCKM binary data (from `3rd/DCKM` style files), you can use:

```bash
vulcan-train --cfg configs/dckm_binary_demo.yaml
```

In `configs/dckm_binary_demo.yaml`, set `DATASET.PARAMS.args.make_it_imbalanced: true`
with `dataset_name: NDSS18` to enable the original DCKM-style NDSS18 imbalance setting
(`imbalanced_ratio` controls the vulnerable/non-vulnerable ratio target).

For more details about environment setup and usage, see `docs/usage.md`.

### Explainability and Coca Integration

Vulcan now includes a Coca-compatible integration path:

- Convert Coca raw json files (`function/slice` layout) to Vulcan JSONL format
- Load converted data through `CocaJSONL`
- Run dual-view explanation (`CocaDualView`) via `vulcan-explain`
- Export sample-level explanation results and global PN/PS/FNS metrics

Typical workflow:

```bash
# 1) Convert Coca raw data to JSONL
python scripts/coca/convert_dataset.py \
  --input-dir /path/to/coca_data \
  --output-dir /path/to/converted_data \
  --detector-hint reveal

# 2) Run explanation with model scoring
vulcan-explain --cfg configs/<your_config>.yaml --split test --ckpt /path/to/model.pth

# 3) Or run explanation without checkpoint using keyword heuristic scoring
vulcan-explain --cfg configs/<your_config>.yaml --split test --skip-load-ckpt --score-mode keyword
```

You can also generate an explain-ready config from a training config:

```bash
python scripts/create_explain_config.py \
  --input-cfg configs/<your_config>.yaml \
  --output-cfg configs/<your_config>.yaml \
  --score-mode model \
  --ckpt /path/to/model.pth
```
### Model Library
Reimplemented detectors:
- [Devign](https://github.com/epicosy/devign)
- [ReGVD](https://github.com/daiquocnguyen/GNN-ReGVD)
- [LineVul](https://github.com/awsm-research/LineVul)
- VulDeePecker
- IVDetect
- DeepWuKong
- VulCNN
- VulBERTa
- TrVD
- DCKM (binary analysis)

Backbones and generic architectures: CodeBERT, GraphCodeBERT, BERT, TextCNN,
TextGCN, BiLSTM, GRU, LSTM, ReGGNN, ReGCN, GGNN, VAE, DBN, Word2Vec, Code2Vec,
MLP, and traditional baselines (Random Forest, SVM, Decision Tree). LLM and
agentic detectors are reached through an OpenAI-compatible interface.

### Supported Datasets
- Big-Vul (MSR_20_CODE)
- Devign (FFmpeg + QEMU)
- CodeXGLUE defect detection
- ReVeal
- DiverseVul
- Draper
- D2A
- VDET
- SARD / NVD
- Coca converted JSONL (`CocaJSONL`)

### Supported Preprocess Methods
- Normalize
- PadSequence
- OneHotEncode
- Tokenize
- VocabularyMapping
- LengthNormalization
- Shuffle

### Supported Representation Methods
- AST graph extractor and builder
- LLVM graph extractor and builder
- Syntax extractor and builder
- Token vectorizers (word2vec, sent2vec)

### Supported Explain Methods
- **CocaDualView** (`vulcan-explain`)
  - factual/counterfactual dual-view explanation
  - PN/PS/FNS aggregate metrics
  - model scoring mode and keyword heuristic scoring mode


### Reproducing the Paper's Experiments

Each experiment in the paper has a driver script and a configuration in this
repository. The experimental conditions of every run (backbone, class ratio,
loss, noise mode and rate, seed, decoding temperature, prompt mode) are set in
these files, and the statistical estimators live in
`src/vulcan/framework/stats/` (BCa bootstrap, TOST equivalence, Wilcoxon,
McNemar).

| Experiment | Driver | Configuration |
|-------|--------|---------------|
| Reproduction fidelity (TOST against published scores) | `scripts/tost_posclass.py` | `configs/published_baselines.yaml` (pre-registered scores) |
| Strict replications on PrimeVul | `scripts/experiments/run_ft_compat.py` (runs the official script), `scripts/experiments/tost_primevul_strict.py`, `scripts/experiments/tost_primevul_vds.py` | settings of the official PrimeVul README |
| Training ratio, loss, and published settings | `scripts/experiments/run_queue.py` | `configs/experiments/corrected_rerun.jsonl`, `configs/experiments/balanced_only.jsonl` |
| Negative-sample source, label sets, temporal and commit-grouped splits, duplicate removal, backbones, transfer | `scripts/experiments/run_queue.py` | `configs/experiments/corrected_rerun.jsonl` |
| Data preparation for these experiments | `scripts/land_datasets.py`, `scripts/experiments/prepare_data.py`, `scripts/experiments/prepare_extra_splits.py` | see `configs/experiments/README.md` |
| Token-frequency baseline | `scripts/experiments/bow_baseline.py` | -- |
| Dataset separability | `scripts/run_similarity_suite.py`, `scripts/run_similarity_audit.py` | dataset entries in `configs/` |
| Leakage audit | `scripts/run_leakage_audit.py`, `scripts/generate_deleaked_splits.py` | -- |
| LLM/agentic distributional reproducibility | `scripts/run_llm_repro.py`, `src/vulcan/llm_eval/` | prompt templates in `src/vulcan/llm_eval/prompt_variants.py`; agent adapters in `src/vulcan/llm_eval/adapters/` |
| Agents at temperature 0 with corrected settings | `scripts/run_llm_repro.py` | `scripts/experiments/patches/` |
| Closed-weight model | `scripts/experiments/run_closed_model.py` | settings in the script |
| Live retrieval augmentation | `scripts/run_llm_repro.py --methods rag`, `scripts/experiments/prep_rag_corpus.py`, `scripts/experiments/rag_retrieval_audit.py` | -- |
| Fine-tuned vs. zero-shot, retrieval overlap | `scripts/run_b3_eval.py`, `scripts/run_b4_overlap.py` | `configs/_b3_linevul.yaml` |
| Efficiency ablation | `scripts/run_ablation_sweep.py` | `configs/bigvul_linevul.yaml` |
| Significance tests | `scripts/refresh_stats_artifacts.py` | -- |

The evaluation sets for the LLM studies are not shipped as files: sampling is
deterministic, so `src/vulcan/llm_eval/eval_dataset.py` regenerates the exact
237 Big-Vul and 300 Devign functions used in the paper from the public test
splits with seed 3407. All prompt templates, including the six paraphrases in
the prompt-sensitivity study, are in `prompt_variants.py` exactly as used.

Figures are produced by the `scripts/plot_*.py` drivers.

### Correction to LineVul and ReGVD Training

Earlier versions of this repository trained LineVul and ReGVD incorrectly: the
models returned probabilities, to which the trainer applied softmax again, and
LineVul received no padding mask. This weakens the training signal, and at strong
class imbalance LineVul could collapse to predicting only the majority class.
Both models now return logits. Discard results of these two models that were
trained with an earlier version.

