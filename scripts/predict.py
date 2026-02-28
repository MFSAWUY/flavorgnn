"""Run inference using a trained or randomly initialized FlavorGNN model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flavorgnn.inference import FlavorPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict flavor labels from SMILES.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--smiles", type=str, nargs="*", default=[])
    parser.add_argument("--input-json", type=str, default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--include-attention", action="store_true")
    args = parser.parse_args()

    smiles: list[str] = []
    if args.input_json:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            smiles = list(payload.get("smiles", []))
        elif isinstance(payload, list):
            smiles = [str(x) for x in payload]
    smiles.extend(args.smiles)

    if not smiles:
        raise ValueError("Provide --smiles ... or --input-json with a smiles list.")

    predictor = FlavorPredictor(config_path=args.config, checkpoint_path=args.checkpoint or None)
    results = predictor.predict(
        smiles=smiles,
        top_k=args.top_k,
        threshold=args.threshold,
        include_attention=args.include_attention,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
