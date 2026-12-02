"""
Precompute CQT features for all audio files using torchaudio (fast) + librosa.
Saves .npy files to {data_dir}/audio_cqt/.
"""

import os
import sys
import argparse
import numpy as np
import librosa
import torchaudio
import torch
from glob import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import warnings

warnings.filterwarnings('ignore')


def extract_cqt(args_tuple):
    wav_path, out_dir, sr, hop_length, n_bins, bpo, f_min = args_tuple
    basename = os.path.splitext(os.path.basename(wav_path))[0]
    out_path = os.path.join(out_dir, f"{basename}.npy")
    if os.path.exists(out_path):
        return f"SKIP {basename}"
    try:
        waveform, orig_sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if orig_sr != sr:
            resampler = torchaudio.transforms.Resample(orig_sr, sr)
            waveform = resampler(waveform)
        y = waveform[0].numpy().astype(np.float64)
        # Clamp bins to Nyquist
        max_possible = int(bpo * np.log2(sr / (2 * max(f_min, 1))))
        actual_n_bins = min(n_bins, max_possible)
        cqt = librosa.cqt(y, sr=sr, hop_length=hop_length, n_bins=actual_n_bins,
                          bins_per_octave=bpo, fmin=f_min, pad_mode='reflect')
        mag = np.abs(cqt).astype(np.float32)
        np.save(out_path, mag)
        return f"OK   {basename} {mag.shape}"
    except Exception as e:
        return f"FAIL {basename}: {e}"


def main():
    parser = argparse.ArgumentParser(description="Precompute CQT features")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--sr", type=int, default=8000)
    parser.add_argument("--hop_length", type=int, default=128)
    parser.add_argument("--n_bins", type=int, default=168)
    parser.add_argument("--bins_per_octave", type=int, default=12)
    parser.add_argument("--f_min", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    audio_dir = os.path.join(args.data_dir, "audio")
    out_dir = os.path.join(args.data_dir, "audio_cqt")
    os.makedirs(out_dir, exist_ok=True)

    wav_files = sorted(glob(os.path.join(audio_dir, "*.wav")))
    if not wav_files:
        print(f"No .wav files found in {audio_dir}")
        return

    print(f"Found {len(wav_files)} wav files in {audio_dir}")
    work = [(f, out_dir, args.sr, args.hop_length, args.n_bins,
             args.bins_per_octave, args.f_min) for f in wav_files]

    t0 = time.time()
    ok = fail = skip = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(extract_cqt, w) for w in work]
        for i, future in enumerate(as_completed(futures)):
            msg = future.result()
            if msg.startswith("OK"):
                ok += 1
            elif msg.startswith("SKIP"):
                skip += 1
            else:
                fail += 1
            if (i + 1) % 50 == 0 or (i + 1) == len(work):
                elapsed = time.time() - t0
                print(f"  [{i+1}/{len(work)}] OK:{ok} SKIP:{skip} FAIL:{fail} ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    print(f"\nDone: {ok} OK, {skip} skipped, {fail} failed in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
