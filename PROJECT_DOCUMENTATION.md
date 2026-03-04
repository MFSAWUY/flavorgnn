# FlavorGNN Project Documentation

## 1. Project Purpose

FlavorGNN is a demo implementation of multilabel flavor prediction for small molecules from SMILES strings.
It provides:

- Data preparation and train/val/test split generation.
- Graph featurization from SMILES (RDKit first, pure-Python fallback).
- Directed message passing neural network (D-MPNN) with attention readout.
- Training, evaluation, CLI inference, and FastAPI inference service.
- Unit tests for core data/model/split behavior.


## 2. How to Use the Project

### 2.1 Environment Setup

Use Python 3.10+ (recommended 3.11 or 3.12).

Install dependencies:

```bash
pip install -r requirements.txt
```

If PyTorch is not already installed:

```bash
pip install -r requirements-full.txt
```

### 2.2 Build Demo Dataset and Splits

```bash
python scripts/build_demo_dataset.py --make-splits
```

Generated files:

- `data/demo_flavor_dataset.csv`
- `data/splits/train.csv`
- `data/splits/val.csv`
- `data/splits/test.csv`

### 2.3 Train

```bash
python scripts/train.py --config configs/base.yaml
```

Key outputs in `artifacts/`:

- `best_model.pt`
- `fit_summary.json`
- `test_metrics.json`
- `train_summary.json`

### 2.4 Evaluate

```bash
python scripts/evaluate.py --config configs/base.yaml --checkpoint artifacts/best_model.pt --split test
```

### 2.5 Predict from CLI

Bash:

```bash
python scripts/predict.py --config configs/base.yaml --checkpoint artifacts/best_model.pt --smiles CCO CC(=O)O c1ccccc1O
```

PowerShell:

```powershell
python scripts/predict.py --config configs/base.yaml --checkpoint artifacts/best_model.pt --smiles "CCO" "CC(=O)O" "c1ccccc1O"
```

JSON input:

```bash
python scripts/predict.py --config configs/base.yaml --checkpoint artifacts/best_model.pt --input-json examples/predict_samples.json
```

### 2.6 Run API

```bash
python scripts/run_api.py --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /v1/health`
- `GET /v1/flavor-labels`
- `POST /v1/predict`

### 2.7 Run Tests

```bash
pytest -q
```

If shell resolution points to another Python environment:

```bash
python -m pytest -q
```


## 3. Underlying Algorithm

### 3.1 Input Representation

Each molecule is represented as:

- Node features `x` with 73 dimensions per atom.
- Directed edge list `edge_index` and edge features `edge_attr` with 14 dimensions.
- Graph-level descriptor vector `global_features` with 16 dimensions.
- Multilabel target vector `y` of length 24 (one per flavor label).

Featurization pipeline:

1. Try RDKit-based featurization for chemically rich descriptors.
1. If RDKit fails or is unavailable, use fallback parser + handcrafted features.

### 3.2 Directed Message Passing

For each layer:

1. Project atom features to hidden state $h0$.
1. Compute directed edge messages from source node states and edge features.
1. Aggregate messages by destination node.
1. Update node state using residual-style concatenation of $h0$ and aggregated message.

Conceptual form:

- $$m(u\rightarrow v) = Wm [h_u ; e_uv]$$
- $$agg_v = \sum_u m(u\rightarrow v)$$
- $$h_v' = ReLU(Wu [h0_v ; agg_v])$$

### 3.3 Attention Readout

Node embeddings are pooled to graph embeddings with attention:

1. Per-node attention scores are computed.
1. Softmax is applied within each graph segment.
1. Weighted node embeddings are summed per graph.
1. Multi-head outputs are averaged into one graph embedding.

### 3.4 Classification Head

The graph embedding is concatenated with global molecular features and passed through an MLP:

1. `Linear -> BatchNorm -> ReLU -> Dropout`
1. `Linear -> BatchNorm -> ReLU -> Dropout`
1. `Linear -> logits(24 labels)`

Predictions use sigmoid probabilities per label.

### 3.5 Training Objective and Metrics

Loss:

- Binary cross-entropy with logits.
- Optional class balancing via per-class $pos_weight = sqrt((neg+1)/(pos+1))$.
- Positive-label smoothing ($1 \rightarrow 1-\epsilon$).

Optimization:

- AdamW optimizer.
- Warmup + cosine LR schedule.
- Optional AMP mixed precision.
- Gradient clipping.
- Early stopping on validation macro-AUROC.

Metrics:

- Macro AUROC (classes with both positive and negative samples).
- Macro average precision (classes with at least one positive sample).
- Macro F1 (at threshold and best threshold search).
- Exact match ratio and hamming loss.


## 4. File-by-File and Code-Block Responsibilities

### 4.1 Top-Level Package

`flavorgnn/__init__.py`

- Exposes `ProjectConfig`, `load_config`, and `FLAVOR_LABELS`.

`flavorgnn/constants.py`

- Defines the canonical 24 flavor labels.
- Defines `LABEL_TO_INDEX` and `INDEX_TO_LABEL`.

`flavorgnn/config.py`

- Dataclass blocks:
  - `DataConfig`
  - `ModelConfig`
  - `TrainingConfig`
  - `InferenceConfig`
  - `ProjectConfig`
- Utility blocks:
  - `_merge_dataclass`: overlays YAML keys onto dataclass instances.
  - `load_config`: loads and merges YAML into full project config.

`flavorgnn/checkpoint.py`

- `load_checkpoint`: safe checkpoint loading helper.
- Uses `weights_only=True` when possible and falls back for compatibility.

### 4.2 Data Layer

`flavorgnn/data/__init__.py`

- Exports `SmilesGraphFeaturizer`, `create_splits`, and dataset helpers when torch is available.

`flavorgnn/data/graph_builder.py`

- Constants blocks for atom types, hybridization, bond/stereo categories.
- Fallback parser blocks:
  - `_tokenize_smiles`
  - `parse_smiles_fallback`
- Feature encoding blocks:
  - `_node_feature_from_fallback`
  - `_edge_feature_from_bond`
  - `_global_features_from_fallback`
- RDKit block:
  - `_featurize_with_rdkit` for full chemistry features.
- Main API block:
  - `SmilesGraphFeaturizer.featurize` selects RDKit or fallback path.

`flavorgnn/data/dataset.py`

- Label conversion blocks:
  - `parse_labels`
  - `labels_to_multihot`
- Storage block:
  - `GraphRecord` dataclass.
- Dataset block:
  - `FlavorGraphDataset` loads CSV, filters/featurizes rows, stores valid records.
- Batch collation block:
  - `collate_graph_batch` merges variable-size graphs into one tensor batch.

`flavorgnn/data/split.py`

- Label parsing/matrix blocks:
  - `parse_labels`
  - `_labels_to_matrix`
- Split strategies:
  - `_random_split`
  - `create_splits` using iterative stratification when available, else random split.

### 4.3 Model Layer

`flavorgnn/model/__init__.py`

- Exports `FlavorDMPNN`.

`flavorgnn/model/layers.py`

- `segment_softmax`: graph-wise softmax over node scores.
- `DirectedMPNNLayer`: one message-passing update step.
- `AttentionReadout`: graph pooling via attention.

`flavorgnn/model/mpnn.py`

- `FlavorDMPNN` model definition.
- `forward`: message passing -> readout -> classifier logits.
- `predict_proba`: sigmoid wrapper for inference.

### 4.4 Training Layer

`flavorgnn/training/__init__.py`

- Exports training utilities and `Trainer`.

`flavorgnn/training/losses.py`

- `compute_pos_weights`: imbalance-aware class weights.
- `smooth_positive_labels`: positive-only label smoothing.
- `multilabel_bce_loss`: BCE loss wrapper with smoothing and optional weights.

`flavorgnn/training/metrics.py`

- `_best_macro_f1_threshold`: threshold sweep for best macro-F1.
- `compute_multilabel_metrics`: AUROC/AP/F1/exact/hamming computation.

`flavorgnn/training/trainer.py`

- `_move_batch_to_device`: tensor-to-device transfer.
- `_build_warmup_cosine_scheduler`: LR schedule builder.
- `Trainer`:
  - `_run_epoch` for train/eval pass.
  - `fit` for full training loop, early stopping, checkpointing.
  - `evaluate` for standalone evaluation.
  - `_save_checkpoint` for artifact serialization.

### 4.5 Inference and API

`flavorgnn/inference/__init__.py`

- Exports `FlavorPredictor`.

`flavorgnn/inference/predictor.py`

- `_make_model`: constructs model from config dimensions.
- `FlavorPredictor`:
  - Initializes featurizer, model, device, and optional checkpoint load.
  - `_build_batch` converts SMILES list into model batch tensors.
  - `predict` returns top-k or thresholded label predictions.

`flavorgnn/api/schemas.py`

- Pydantic request/response models for health, labels, and prediction APIs.

`flavorgnn/api/app.py`

- FastAPI app assembly and singleton predictor construction.
- Endpoint blocks:
  - `health`
  - `flavor_labels`
  - `predict`

### 4.6 CLI Scripts

`scripts/build_demo_dataset.py`

- Synthetic dataset generation logic.
- `infer_labels`: rule-based pseudo-label assignment.
- `build_smiles_pool`: deterministic molecule pool creation.
- `build_dataset`: row assembly and coverage balancing across 24 labels.
- `main`: CLI entrypoint and optional split generation.

`scripts/train.py`

- `set_seed`: reproducibility setup.
- `main`: config load, split checks, dataset loaders, model/trainer construction, training + evaluation.

`scripts/evaluate.py`

- `main`: loads checkpoint and split, runs forward passes, prints JSON metrics.

`scripts/predict.py`

- `main`: loads SMILES from args/JSON, runs predictor, prints JSON predictions.

`scripts/run_api.py`

- `main`: starts uvicorn with configured host/port.

### 4.7 Tests

`tests/conftest.py`

- Adds repository root to import path.
- Provides `workspace_tmp_path` fixture for sandbox-safe temporary directories.

`tests/test_dataset.py`

- Verifies feature dimensionality and graph batch collation behavior.

`tests/test_model.py`

- Verifies `FlavorDMPNN` forward pass output shape.

`tests/test_split.py`

- Verifies split creation produces train/val/test CSV files.


## 5. Notes and Troubleshooting

- If `pytest` import fails, ensure tests run from project root and use `python -m pytest -q`.
- In PowerShell, quote SMILES strings containing `(` or `)` to avoid command parsing errors.
- If RDKit is installed but fails on a given SMILES, the fallback parser path is used for robustness.
- This dataset is synthetic and intended for functional validation, not scientific benchmarking.
