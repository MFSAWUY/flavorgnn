from __future__ import annotations

import pandas as pd

from flavorgnn.data.dataset import FlavorGraphDataset, collate_graph_batch
from flavorgnn.data.graph_builder import SmilesGraphFeaturizer


def test_featurizer_dimensions() -> None:
    featurizer = SmilesGraphFeaturizer(use_rdkit_if_available=False)
    graph = featurizer.featurize("CCO")
    assert len(graph["x"]) >= 2
    assert len(graph["x"][0]) == 73
    assert len(graph["edge_attr"][0]) == 14
    assert len(graph["global_features"]) == 16


def test_dataset_and_collate(workspace_tmp_path) -> None:
    csv_path = workspace_tmp_path / "tiny.csv"
    pd.DataFrame(
        [
            {"smiles": "CCO", "labels": "sweet;alcoholic"},
            {"smiles": "CC(=O)O", "labels": "sour;astringent"},
        ]
    ).to_csv(csv_path, index=False)

    featurizer = SmilesGraphFeaturizer(use_rdkit_if_available=False)
    dataset = FlavorGraphDataset(csv_path, featurizer=featurizer)
    batch = collate_graph_batch([dataset[0], dataset[1]])

    assert batch["x"].ndim == 2
    assert batch["edge_index"].shape[0] == 2
    assert batch["edge_attr"].ndim == 2
    assert batch["global_features"].shape[0] == 2
    assert batch["y"].shape[0] == 2
