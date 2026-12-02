"""
================================================================================
One-Click Launcher for Biomedical Audio Deep Learning Experiments
================================================================================
Usage:
    # Quick start - Mel-spectrogram baseline on CirCor
    python run.py

    # Run specific representation
    python run.py --repr encodec_token --dataset circor

    # Run all 7 representations
    python run.py --all

    # Full experiment: both datasets, all representations
    python run.py --full
================================================================================
"""

import os
import sys
import argparse
import subprocess
import json
from datetime import datetime
from pathlib import Path

import torch


def check_environment():
    """Check and report environment status."""
    print("=" * 60)
    print(" Environment Check")
    print("=" * 60)

    # Python version
    import platform
    print(f"  Python:     {platform.python_version()}")
    print(f"  OS:         {platform.system()} {platform.release()}")
    print(f"  Processor:  {platform.processor()}")

    # PyTorch
    print(f"  PyTorch:    {torch.__version__}")
    print(f"  CUDA:       {'Yes - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No'}")
    if torch.cuda.is_available():
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU Memory: {mem_gb:.1f} GB")

    # Dependencies
    deps = {
        'torchaudio': 'Audio processing',
        'transformers': 'SSL models (wav2vec2, HuBERT, EnCodec)',
        'sklearn': 'Metrics',
        'pandas': 'Data handling',
        'numpy': 'Numerical computing',
        'tensorboard': 'Logging (optional)',
    }
    missing = []
    for pkg, desc in deps.items():
        try:
            __import__(pkg)
            print(f"  [{pkg:<16s}] OK")
        except ImportError:
            print(f"  [{pkg:<16s}] MISSING - {desc}")
            missing.append(pkg)

    if missing:
        print(f"\n  [!] Missing packages. Install with:")
        print(f"      pip install {' '.join(missing)}")
        return False
    return True


def check_datasets(data_dir='./data'):
    """Check if datasets are prepared."""
    print("\n" + "=" * 60)
    print(" Dataset Check")
    print("=" * 60)

    datasets = {
        'circor': os.path.join(data_dir, 'physionet_circor_2016', 'labels.csv'),
        'icbhi': os.path.join(data_dir, 'icbhi_2017', 'labels.csv'),
    }

    ready = True
    for name, path in datasets.items():
        if os.path.exists(path):
            import pandas as pd
            df = pd.read_csv(path)
            print(f"  [{name:<8s}] OK - {len(df)} samples")
        else:
            print(f"  [{name:<8s}] NOT FOUND - Expected: {path}")
            ready = False

    if not ready:
        print(f"\n  [!] Some datasets not found. Please:")
        print(f"      1. Download datasets manually (see DATASETS.md)")
        print(f"      2. Place them in: {os.path.abspath(data_dir)}")
        print(f"      3. Run: python scripts/prepare_datasets.py")
    return ready


def run_experiment(repr_name, dataset, epochs=100, **kwargs):
    """Run a single experiment."""
    cmd = [
        sys.executable, 'train.py',
        '--representation', repr_name,
        '--dataset', dataset,
        '--epochs', str(epochs),
        '--num_workers', '0',  # Windows safe
    ]
    for k, v in kwargs.items():
        if isinstance(v, bool):
            if v:
                cmd.append(f'--{k}')
        else:
            cmd.extend([f'--{k}', str(v)])

    print(f"\n  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description='One-click experiment launcher')
    parser.add_argument('--repr', type=str, default='mel_spectrogram',
                        help='Representation to run')
    parser.add_argument('--dataset', type=str, default='circor',
                        choices=['circor', 'icbhi'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--all', action='store_true',
                        help='Run all 7 representations')
    parser.add_argument('--full', action='store_true',
                        help='Full experiment: both datasets, all representations')
    parser.add_argument('--skip-check', action='store_true',
                        help='Skip environment check')
    parser.add_argument('--freeze-ssl', action='store_true',
                        help='Freeze SSL encoder for Route 2')
    parser.add_argument('--bandwidth', type=float, default=6.0)
    parser.add_argument('--mixed-precision', action='store_true')
    args = parser.parse_args()

    print("\n" + "#" * 60)
    print("# Biomedical Audio DL - Experiment Launcher")
    print("#" * 60)

    # Environment check
    if not args.skip_check:
        if not check_environment():
            sys.exit(1)
        if not check_datasets():
            sys.exit(1)

    # Determine what to run
    if args.full:
        datasets = ['circor', 'icbhi']
        representations = [
            'mel_spectrogram', 'raw_waveform', 'mfcc', 'cqt',
            'wav2vec2', 'hubert',
            'encodec_token'
        ]
    elif args.all:
        datasets = [args.dataset]
        representations = [
            'mel_spectrogram', 'raw_waveform', 'mfcc', 'cqt',
            'wav2vec2', 'hubert',
            'encodec_token'
        ]
    else:
        datasets = [args.dataset]
        representations = [args.repr]

    # Run experiments
    results = []
    total = len(datasets) * len(representations)
    idx = 0

    for dataset in datasets:
        for repr_name in representations:
            idx += 1
            print(f"\n{'='*60}")
            print(f" [{idx}/{total}] {repr_name} on {dataset}")
            print(f"{'='*60}")

            extra = {}
            if repr_name in ['wav2vec2', 'hubert'] and args.freeze_ssl:
                extra['freeze_encoder'] = True
            if repr_name == 'encodec_token':
                extra['bandwidth'] = args.bandwidth
            if args.mixed_precision:
                extra['mixed_precision'] = True

            success = run_experiment(repr_name, dataset, args.epochs, **extra)
            results.append({
                'representation': repr_name,
                'dataset': dataset,
                'success': success,
                'timestamp': datetime.now().isoformat()
            })

    # Final summary
    print(f"\n{'='*60}")
    print(" ALL EXPERIMENTS COMPLETE")
    print(f"{'='*60}")
    for r in results:
        status = "OK" if r['success'] else "FAILED"
        print(f"  [{status}] {r['representation']} on {r['dataset']}")

    # Save summary
    summary_path = f'logs/experiment_summary_{datetime.now():%Y%m%d_%H%M%S}.json'
    os.makedirs('logs', exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Summary saved: {summary_path}")


if __name__ == '__main__':
    main()
