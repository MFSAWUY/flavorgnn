from __future__ import annotations

import pandas as pd

from flavorgnn.data.split import create_splits


def test_create_splits(workspace_tmp_path) -> None:
    dataset = workspace_tmp_path / "demo.csv"
    pd.DataFrame(
        [
            {"smiles": "CCO", "labels": "sweet;alcoholic"},
            {"smiles": "CCN", "labels": "bitter;spicy"},
            {"smiles": "CC(=O)O", "labels": "sour;astringent"},
            {"smiles": "c1ccccc1O", "labels": "floral;herbal"},
            {"smiles": "CCCCCCCC", "labels": "fatty"},
            {"smiles": "CCS", "labels": "sulfurous;earthy"},
            {"smiles": "CCOC(=O)C", "labels": "fruity;citrus"},
            {"smiles": "CCCl", "labels": "metallic"},
            {"smiles": "CC#N", "labels": "cooling"},
            {"smiles": "NCC(=O)O", "labels": "umami;kokumi"},
        ]
    ).to_csv(dataset, index=False)

    out_dir = workspace_tmp_path / "splits"
    split_paths = create_splits(dataset, out_dir, random_seed=7)
    assert split_paths["train"].exists()
    assert split_paths["val"].exists()
    assert split_paths["test"].exists()
