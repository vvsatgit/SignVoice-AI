"""Inspect the collected landmark dataset: counts, signers and quality issues.

Example (run from backend/):
    python -m ml.inspect_dataset --dataset-dir data/datasets
"""

from __future__ import annotations

import argparse
import json

from .dataset import dataset_stats, list_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect SignVoice landmark dataset health.")
    parser.add_argument("--dataset-dir", default="data/datasets")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON only.")
    parser.add_argument("--list", action="store_true", help="Also list each sample's metadata.")
    args = parser.parse_args()

    stats = dataset_stats(args.dataset_dir)
    samples = list_samples(args.dataset_dir) if args.list else []
    if args.json:
        payload = dict(stats)
        if args.list:
            payload["samples"] = samples
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    print("SignVoice AI dataset inspection")
    print(f"Dataset directory : {args.dataset_dir}")
    print(f"Feature version   : {stats['feature_version']} ({stats['feature_dim']} features)")
    print(f"Expected window   : {stats['sequence_length']} frames at {stats['target_fps']} fps")
    print(f"Total samples     : {stats['total_samples']}")
    print(f"Signs with data   : {stats['num_labels']}")
    print(f"Signers           : {stats['num_signers']} ({', '.join(stats['signers']) or 'none'})")
    print(f"Sessions          : {stats['num_sessions']}")
    if stats["per_label"]:
        print("\nSamples per sign (minimum 3 required for training):")
        for label, count in stats["per_label"].items():
            flag = "OK" if count >= stats["min_samples_per_class"] else "NEED MORE"
            print(f"  {label:<14} {count:>4}  {flag}")
    else:
        print("\nNo samples collected yet. Use the Sign Training page or ml.collect_data.")
    if stats["issues"]:
        print("\nSkipped files / issues:")
        for issue in stats["issues"]:
            print(f"  - {issue}")
    else:
        print("\nNo corrupted or incompatible files were found.")
    if args.list and samples:
        print("\nSamples:")
        for sample in samples:
            print(
                f"  {sample['sample_id']}  {sample['label']:<14} signer={sample['signer_id']:<14} "
                f"frames={sample['frames']:<3} duration={sample['duration_ms']} ms  {sample['timestamp']}"
            )


if __name__ == "__main__":
    main()
