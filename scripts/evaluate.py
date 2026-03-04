"""Evaluate a trained FlavorGNN checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flavorgnn.checkpoint import load_checkpoint
from flavorgnn.config import load_config
from flavorgnn.data import FlavorGraphDataset, SmilesGraphFeaturizer, collate_graph_batch
from flavorgnn.model import FlavorDMPNN
from flavorgnn.training.metrics import compute_multilabel_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FlavorGNN.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint_path = Path(args.checkpoint or cfg.inference.checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    split_csv = Path(cfg.data.split_dir) / f"{args.split}.csv"
    if not split_csv.exists():
        raise FileNotFoundError(f"Split file not found: {split_csv}")

    featurizer = SmilesGraphFeaturizer(
        use_rdkit_if_available=cfg.data.use_rdkit_if_available,
        max_atomic_number=cfg.model.max_atomic_number,
    )
    dataset = FlavorGraphDataset(split_csv, featurizer=featurizer, max_smiles_length=cfg.data.max_smiles_length)
    loader = DataLoader(dataset, batch_size=cfg.training.batch_size, shuffle=False, collate_fn=collate_graph_batch)

    sample = dataset[0]
    model = FlavorDMPNN(
        node_feature_dim=int(sample["x"].shape[1]),
        edge_feature_dim=int(sample["edge_attr"].shape[1]),
        global_feature_dim=int(sample["global_features"].shape[0]),
        d_model=cfg.model.d_model,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        hidden_1=cfg.model.hidden_1,
        hidden_2=cfg.model.hidden_2,
        attention_heads=cfg.model.attention_heads,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.device != "cpu" else "cpu")
    payload = load_checkpoint(checkpoint_path, map_location=device)
    model.load_state_dict(payload.get("model_state", payload), strict=False)
    model.to(device)
    model.eval()

    all_logits = []
    all_targets = []
    with torch.no_grad():
        for batch in loader:
            for key, value in list(batch.items()):
                if isinstance(value, torch.Tensor):
                    batch[key] = value.to(device)
            out = model(batch)["logits"]
            all_logits.append(out.cpu())
            all_targets.append(batch["y"].cpu())

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    metrics = compute_multilabel_metrics(logits=logits, targets=targets)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
