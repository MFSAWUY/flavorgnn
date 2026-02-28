"""Build a reproducible demo dataset for FlavorGNN.

This dataset is synthetic and intended for pipeline validation, not production
scientific claims.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flavorgnn.constants import FLAVOR_LABELS
from flavorgnn.data.split import create_splits


ANCHOR_LABELS: dict[str, list[str]] = {
    "sweet": ["CCO", "CCCO", "CC(C)O"],
    "bitter": ["CCN", "CN(C)C", "c1ccncc1"],
    "sour": ["CC(=O)O", "CCC(=O)O", "O=C(O)C"],
    "salty": ["[Na+].[Cl-]", "[K+].[Cl-]", "CC(=O)[O-].[Na+]"],
    "umami": ["NCC(=O)O", "CC(=O)N", "NC(=O)CCC(N)C(=O)O"],
    "fruity": ["CCOC(=O)C", "CCOC(=O)CC", "CC(C)OC(=O)C"],
    "floral": ["c1ccccc1O", "COc1ccccc1", "c1ccc(cc1)O"],
    "spicy": ["CCN(CC)CC", "CC(C)NCC", "CC(C)CCN"],
    "herbal": ["c1ccccc1", "c1ccccc1C", "c1ccc(cc1)C"],
    "fatty": ["CCCCCCCC", "CCCCCCCCC", "CCCCCCCCCC"],
    "smoky": ["c1ccccc1O", "c1ccc(cc1)O", "Cc1ccccc1"],
    "nutty": ["CC1=CC=CC=C1", "CCc1ccccc1", "NC1=CC=CC=C1"],
    "caramel": ["CC(=O)C", "CCC(=O)C", "CC(=O)CC"],
    "vanilla": ["COc1ccc(cc1)O", "COC(=O)c1ccccc1", "COc1ccccc1O"],
    "citrus": ["CC=C(C)C", "CCOC(=O)C=C", "C=C(C)CO"],
    "mint": ["CC(C)C(O)C", "CC(C)CO", "CC(C)C(O)CC"],
    "woody": ["c1ccccc1CC", "c1ccccc1CCC", "CCc1ccccc1"],
    "earthy": ["CCS", "CCC", "CCSC"],
    "sulfurous": ["CCS", "CCSS", "CS(=O)C"],
    "alcoholic": ["CCO", "CCCO", "CCCCO"],
    "astringent": ["O=C(O)c1ccccc1", "CC(=O)O", "OC(=O)CC"],
    "cooling": ["CC#N", "CCC#N", "CC(C)#N"],
    "metallic": ["CCCl", "CCBr", "CCI"],
    "kokumi": ["NC(=O)CCS", "NCC(=O)N", "CC(=O)NCC"],
}


AROMATIC_SMILES = [
    "c1ccccc1",
    "c1ccccc1O",
    "c1ccncc1",
    "c1ccc(cc1)O",
    "c1ccc(cc1)C",
    "COc1ccccc1",
]


def infer_labels(smiles: str) -> set[str]:
    labels: set[str] = set()
    s = smiles

    if "O" in s:
        labels.add("sweet")
    if "N" in s:
        labels.add("bitter")
    if "(=O)O" in s or "C(=O)[O-]" in s:
        labels.update({"sour", "astringent"})
    if "Na" in s or "K" in s or "[Na" in s or "[K" in s:
        labels.add("salty")
    if "C(=O)N" in s:
        labels.update({"umami", "kokumi"})
    if "S" in s:
        labels.add("sulfurous")
    if "C#N" in s or "#N" in s:
        labels.add("cooling")
    if "Cl" in s or "Br" in s or "I" in s:
        labels.add("metallic")
    if "COC" in s:
        labels.add("vanilla")
    if "c1" in s or "c" in s:
        labels.update({"herbal", "woody"})
    if "c1" in s and "O" in s:
        labels.update({"floral", "smoky"})
    if "C=C" in s or "OC(=O)" in s:
        labels.update({"fruity", "citrus"})
    if s.count("C") >= 8:
        labels.add("fatty")
    if "CC(=O)" in s:
        labels.add("caramel")
    if s.endswith("O") or "CCO" in s:
        labels.add("alcoholic")
    if "CCN" in s or "NCC" in s:
        labels.add("spicy")
    if "c1" in s and "N" in s:
        labels.add("nutty")
    if "CCS" in s:
        labels.add("earthy")

    if not labels:
        labels.add("earthy")
    return labels


def build_smiles_pool() -> list[str]:
    pool = set()
    for n in range(3, 11):
        chain = "C" * n
        pool.add(chain)
        pool.add(chain + "O")
        pool.add(chain + "N")
        pool.add(chain + "(=O)O")
        pool.add("O=" + chain)
        pool.add(chain + "Cl")
        pool.add(chain + "Br")
        pool.add(chain + "S")
        pool.add(chain + "#N")
        pool.add("CCOC(=O)" + "C" * max(n - 2, 1))
        pool.add("CC(=O)" + "C" * max(n - 1, 1))
    pool.update(AROMATIC_SMILES)
    for label_smiles in ANCHOR_LABELS.values():
        pool.update(label_smiles)
    return sorted(pool)


def build_dataset(seed: int) -> pd.DataFrame:
    random.seed(seed)
    smiles_pool = build_smiles_pool()

    reverse_anchors: dict[str, set[str]] = {}
    for label, smiles_list in ANCHOR_LABELS.items():
        for smi in smiles_list:
            reverse_anchors.setdefault(smi, set()).add(label)

    rows = []
    for i, smiles in enumerate(smiles_pool):
        labels = infer_labels(smiles)
        labels.update(reverse_anchors.get(smiles, set()))

        for label in FLAVOR_LABELS:
            if random.random() < 0.02:
                labels.add(label)

        rows.append(
            {
                "molecule_id": f"MOL_{i:04d}",
                "smiles": smiles,
                "labels": ";".join(sorted(labels)),
            }
        )

    frame = pd.DataFrame(rows)

    # Guarantee all 24 labels are represented at least twice.
    label_counts = {label: 0 for label in FLAVOR_LABELS}
    for labels in frame["labels"].tolist():
        for label in labels.split(";"):
            if label in label_counts:
                label_counts[label] += 1

    for label, count in label_counts.items():
        if count >= 2:
            continue
        anchors = ANCHOR_LABELS.get(label, [])
        for smiles in anchors:
            row = frame.loc[frame["smiles"] == smiles]
            if row.empty:
                continue
            idx = row.index[0]
            existing = set(frame.at[idx, "labels"].split(";"))
            existing.add(label)
            frame.at[idx, "labels"] = ";".join(sorted(existing))

    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FlavorGNN demo dataset.")
    parser.add_argument("--output", type=str, default="data/demo_flavor_dataset.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--make-splits", action="store_true")
    parser.add_argument("--split-dir", type=str, default="data/splits")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    frame = build_dataset(seed=args.seed)
    frame.to_csv(output, index=False)
    print(f"Wrote dataset: {output} ({len(frame)} rows)")

    if args.make_splits:
        split_paths = create_splits(
            dataset_csv=output,
            output_dir=args.split_dir,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            random_seed=args.seed,
        )
        for name, path in split_paths.items():
            print(f"{name}: {path}")


if __name__ == "__main__":
    main()
