"""Train FlavorGNN on the demo or custom dataset."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flavorgnn.config import load_config
from flavorgnn.data import FlavorGraphDataset, SmilesGraphFeaturizer, collate_graph_batch, create_splits
from flavorgnn.model import FlavorDMPNN
from flavorgnn.training import Trainer, compute_pos_weights


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FlavorGNN.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--rebuild-splits", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    split_dir = Path(cfg.data.split_dir)
    train_csv = split_dir / "train.csv"
    val_csv = split_dir / "val.csv"
    test_csv = split_dir / "test.csv"

    if args.rebuild_splits or not (train_csv.exists() and val_csv.exists() and test_csv.exists()):
        create_splits(
            dataset_csv=cfg.data.dataset_csv,
            output_dir=cfg.data.split_dir,
            train_ratio=cfg.data.train_ratio,
            val_ratio=cfg.data.val_ratio,
            test_ratio=cfg.data.test_ratio,
            random_seed=cfg.data.random_seed,
        )

    featurizer = SmilesGraphFeaturizer(
        use_rdkit_if_available=cfg.data.use_rdkit_if_available,
        max_atomic_number=cfg.model.max_atomic_number,
    )

    train_dataset = FlavorGraphDataset(train_csv, featurizer=featurizer, max_smiles_length=cfg.data.max_smiles_length)
    val_dataset = FlavorGraphDataset(val_csv, featurizer=featurizer, max_smiles_length=cfg.data.max_smiles_length)
    test_dataset = FlavorGraphDataset(test_csv, featurizer=featurizer, max_smiles_length=cfg.data.max_smiles_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_graph_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_graph_batch,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_graph_batch,
    )

    sample = train_dataset[0]
    node_feature_dim = int(sample["x"].shape[1])
    edge_feature_dim = int(sample["edge_attr"].shape[1])
    global_feature_dim = int(sample["global_features"].shape[0])

    cfg.model.edge_feature_dim = edge_feature_dim
    cfg.model.global_feature_dim = global_feature_dim

    model = FlavorDMPNN(
        node_feature_dim=node_feature_dim,
        edge_feature_dim=edge_feature_dim,
        global_feature_dim=global_feature_dim,
        d_model=cfg.model.d_model,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        hidden_1=cfg.model.hidden_1,
        hidden_2=cfg.model.hidden_2,
        attention_heads=cfg.model.attention_heads,
    )

    train_targets = torch.stack([item["y"] for item in train_dataset], dim=0)
    pos_weight = compute_pos_weights(train_targets)

    trainer = Trainer(model=model, config=cfg, pos_weight=pos_weight)
    summary = trainer.fit(train_loader=train_loader, val_loader=val_loader)
    test_metrics = trainer.evaluate(test_loader)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    (out_dir / "fit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Training complete.")
    print(json.dumps({"best_epoch": summary["best_epoch"], "best_val_macro_auroc": summary["best_val_macro_auroc"]}, indent=2))
    print("Test metrics:")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
