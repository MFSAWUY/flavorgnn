from __future__ import annotations

import pandas as pd

from flavorgnn.data.dataset import FlavorGraphDataset, collate_graph_batch
from flavorgnn.data.graph_builder import SmilesGraphFeaturizer
from flavorgnn.model import FlavorDMPNN


def test_model_forward(workspace_tmp_path) -> None:
    csv_path = workspace_tmp_path / "tiny_model.csv"
    pd.DataFrame(
        [
            {"smiles": "CCO", "labels": "sweet;alcoholic"},
            {"smiles": "CCN", "labels": "bitter;spicy"},
            {"smiles": "c1ccccc1O", "labels": "floral;herbal"},
        ]
    ).to_csv(csv_path, index=False)

    featurizer = SmilesGraphFeaturizer(use_rdkit_if_available=False)
    dataset = FlavorGraphDataset(csv_path, featurizer=featurizer)
    batch = collate_graph_batch([dataset[0], dataset[1], dataset[2]])

    model = FlavorDMPNN(
        node_feature_dim=batch["x"].shape[1],
        edge_feature_dim=batch["edge_attr"].shape[1],
        global_feature_dim=batch["global_features"].shape[1],
    )
    out = model(batch)
    assert "logits" in out
    assert out["logits"].shape[0] == 3
    assert out["logits"].shape[1] == 24
