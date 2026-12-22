"""Phase 1 CLI. Run from the project root."""
import argparse
import json
from vitasense.data import prepare

def main():
    parser = argparse.ArgumentParser(description="Validate and prepare VitaSense data")
    parser.add_argument("--source", default="data/raw/vitamin_deficiency_disease_dataset_20260123.csv")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.source, args.output, args.seed)
    print(json.dumps({k: result[k] for k in ("source_sha256", "train_class_counts", "test_class_counts", "feature_tiers")}, indent=2))
    print(f"Prepared artifacts in {args.output}")

if __name__ == "__main__":
    main()
