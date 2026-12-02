"""
Prepare COUGHVID dataset: create labels.csv with train/val/test splits.
Uses existing JSON metadata files to extract cough labels.

Metadata format (COVID-Cough dataset):
  { "cough_detected": 0/1, ... }

Output: data/coughvid/labels.csv with columns: filename, label, split
  label: 0=non-cough, 1=cough
  split: train (70%), val (15%), test (15%)
"""

import os
import json
import csv
import random
import argparse
from glob import glob


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare COUGHVID labels.csv")
    parser.add_argument("--data_dir", default="./data/coughvid",
                        help="COUGHVID data directory")
    parser.add_argument("--audio_dir", default=None,
                        help="Audio directory (default: data_dir/audio)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.audio_dir is None:
        args.audio_dir = os.path.join(args.data_dir, "audio")
    return args


def load_metadata(data_dir):
    """Load JSON metadata files and extract cough labels."""
    labels = {}
    json_files = glob(os.path.join(data_dir, "*.json"))
    print(f"Found {len(json_files)} JSON metadata files")

    for jf in json_files:
        base = os.path.splitext(os.path.basename(jf))[0]
        try:
            with open(jf, "r") as f:
                meta = json.load(f)
            # COUGHVID: cough_detected is a float probability 0-1 (stored as string in JSON)
            cough_raw = meta.get("cough_detected", None)
            if cough_raw is not None:
                cough_val = float(cough_raw)
                labels[base] = 1 if cough_val > 0.5 else 0
        except (json.JSONDecodeError, KeyError, Exception) as e:
            print(f"  WARN: skipping {jf}: {e}")

    print(f"Loaded {len(labels)} labels from JSON metadata")
    return labels


def main():
    args = parse_args()
    random.seed(args.seed)

    # Collect all .wav files
    wav_files = glob(os.path.join(args.audio_dir, "*.wav"))
    if not wav_files:
        print(f"No .wav files found in {args.audio_dir}")
        print("Run convert_webm_to_wav.py first!")
        return

    # Load metadata
    labels = load_metadata(args.data_dir)

    # Build label list
    samples = []
    labeled = unlabeled = 0
    for wav_path in wav_files:
        base = os.path.splitext(os.path.basename(wav_path))[0]
        if base in labels:
            samples.append((os.path.basename(wav_path), labels[base]))
            labeled += 1
        else:
            # Unlabeled: use filename heuristic
            # Some COUGHVID files have cough_ prefix for cough, non-cough otherwise
            if "cough" in base.lower():
                samples.append((os.path.basename(wav_path), 1))
            else:
                samples.append((os.path.basename(wav_path), 0))
            unlabeled += 1

    print(f"Labeled: {labeled}, Unlabeled (heuristic): {unlabeled}, Total: {len(samples)}")

    # Shuffle and split
    random.shuffle(samples)
    n = len(samples)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)

    # Write labels.csv
    out_path = os.path.join(args.data_dir, "labels.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label", "split"])
        for (fname, label), split in zip(samples, splits):
            writer.writerow([fname, label, split])

    # Stats
    from collections import Counter
    label_dist = Counter()
    for _, label, split in zip(*zip(*samples), splits):
        label_dist[(split, label)] += 1

    print(f"\nLabels written to {out_path}")
    print(f"Distribution:")
    for split_name in ["train", "val", "test"]:
        c0 = label_dist.get((split_name, 0), 0)
        c1 = label_dist.get((split_name, 1), 0)
        total = c0 + c1
        if total > 0:
            print(f"  {split_name}: {total} samples (non-cough: {c0}, cough: {c1}, "
                  f"cough%: {c1/total*100:.1f}%)")


if __name__ == "__main__":
    main()
