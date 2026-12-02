"""Precompute and cache EnCodec tokens for entire dataset."""

import os
import sys
import argparse
import torch
from tqdm import tqdm
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from features.audio_representations import EnCodecTokenExtractor
from data.datasets import BiomedicalAudioDataset


def precompute_tokens(data_dir, output_dir, split='train', sr=8000, duration=5.0, bandwidth=6.0):
    os.makedirs(output_dir, exist_ok=True)

    dataset = BiomedicalAudioDataset(
        data_dir=data_dir,
        split=split,
        target_sr=sr,
        target_duration=duration
    )

    if len(dataset) == 0:
        print(f"ERROR: No samples found for split='{split}' in {data_dir}")
        return

    print(f"Precomputing tokens for {len(dataset)} {split} samples...")
    print(f"Output directory: {output_dir}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    extractor = EnCodecTokenExtractor(bandwidth=bandwidth, max_frames=1500).to(device)
    extractor.eval()

    skipped = 0
    success = 0

    for i in tqdm(range(len(dataset)), desc=f"{split}"):
        sample = dataset[i]
        waveform = sample['waveform']
        filename = sample['filename']

        token_filename = filename.replace('.wav', f'_bw{bandwidth}.pt')
        token_path = os.path.join(output_dir, token_filename)

        if os.path.exists(token_path):
            skipped += 1
            continue

        try:
            with torch.no_grad():
                w = waveform.unsqueeze(0).to(device)  # (1, 1, samples) after unsqueeze since waveform is (1, samples)
                tokens = extractor(w, sr=sr)
                tokens = tokens.squeeze(0).cpu()

            torch.save(tokens, token_path)
            success += 1
        except Exception:
            skipped += 1

    print(f"  Done: {success} computed, {skipped} skipped/cached")


def main():
    parser = argparse.ArgumentParser(description='Precompute EnCodec tokens')
    parser.add_argument('--data_dir', type=str, default='./data/coughvid')
    parser.add_argument('--output_dir', type=str, default='./data/coughvid/tokens')
    parser.add_argument('--bandwidth', type=float, default=6.0)
    parser.add_argument('--sr', type=int, default=8000)
    parser.add_argument('--duration', type=float, default=5.0)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    args = parser.parse_args()

    print("=" * 60)
    print("EnCodec Token Precomputation")
    print("=" * 60)
    print(f"Dataset: {args.data_dir}")
    print(f"Bandwidth: {args.bandwidth} kbps")
    print(f"Output: {args.output_dir}")

    for split in args.splits:
        split_dir = os.path.join(args.output_dir, split)
        precompute_tokens(args.data_dir, split_dir, split, args.sr, args.duration, args.bandwidth)

    total_tokens = sum(1 for _ in Path(args.output_dir).rglob('*.pt'))
    total_size_mb = sum(os.path.getsize(f) for f in Path(args.output_dir).rglob('*.pt')) / (1024*1024)
    print(f"\nTotal: {total_tokens} token files, {total_size_mb:.1f} MB")
    print("Precomputation complete!")


if __name__ == '__main__':
    main()
