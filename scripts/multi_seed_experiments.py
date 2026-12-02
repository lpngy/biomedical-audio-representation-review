"""
Task 2: Multi-seed experiments (seeds 42, 123, 456) for statistical significance.
"""
import os, sys, json, csv, subprocess, argparse, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings('ignore')

SEEDS = [42, 123, 456]

# Required combinations from experiments_todo.md
REQUIRED = {
    'coughvid': ['mfcc', 'cqt', 'mel_spectrogram', 'encodec_token'],
    'circor':   ['mel_spectrogram', 'hubert', 'mfcc'],
    'icbhi':    ['mfcc', 'hubert', 'mel_spectrogram'],
}

# Map short names to the representation string used in code
REPR_SHORT = {
    'mel_spectrogram': 'mel_spectrogram',
    'mfcc': 'mfcc',
    'cqt': 'cqt',
    'hubert': 'hubert',
    'encodec_token': 'encodec_token',
}

PREDICTIONS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'predictions')
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints')
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
EXP_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'train.py')


def get_metrics_from_predictions(dataset, repr_name):
    """Compute Acc and F1 from saved predictions."""
    pred_dir = os.path.join(PREDICTIONS_DIR, dataset, repr_name)
    y_true = np.load(os.path.join(pred_dir, 'y_true.npy'))
    y_pred = np.load(os.path.join(pred_dir, 'y_pred.npy'))
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    return acc, f1


def run_training(dataset, repr_name, seed):
    """Run training for given combination, return (acc, f1)."""
    exp_name = f'multiseed_{dataset}_{repr_name}_seed{seed}'
    ckpt_path = os.path.join(CHECKPOINT_DIR, exp_name, 'best_model.pt')
    log_path = os.path.join(LOG_DIR, exp_name, 'results.json')

    # Skip if already done
    if os.path.exists(log_path):
        print(f'  EXISTS: {exp_name} — loading results')
        with open(log_path) as f:
            results = json.load(f)
        return results['test_metrics']['accuracy'], results['test_metrics']['f1_macro']

    print(f'  RUNNING: {exp_name}')
    
    cmd = [
        sys.executable, EXP_SCRIPT,
        '--dataset', dataset,
        '--representation', repr_name,
        '--seed', str(seed),
        '--epochs', '100',
        '--mixed_precision',
        '--batch_size', '16' if dataset in ['circor', 'icbhi'] else '32',
        '--exp_name', exp_name,
        '--num_workers', '0',
    ]
    
    if repr_name in ['wav2vec2', 'hubert']:
        cmd.append('--freeze_encoder')
    if repr_name == 'encodec_token':
        cmd.extend(['--bandwidth', '6.0', '--n_quantizers', '8'])
    
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    
    if result.returncode != 0:
        print(f'  FAILED: {exp_name}')
        print(f'    stderr: {result.stderr[:500]}')
        return None, None
    
    if os.path.exists(log_path):
        with open(log_path) as f:
            results = json.load(f)
        return results['test_metrics']['accuracy'], results['test_metrics']['f1_macro']
    
    return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fast', action='store_true', help='Seed 42 only (from existing checkpoints)')
    args = parser.parse_args()
    
    rows = []
    seeds_to_run = [42] if args.fast else SEEDS
    
    for dataset in ['coughvid', 'circor', 'icbhi']:
        for repr_name in REQUIRED[dataset]:
            for seed in seeds_to_run:
                # For seed=42, use existing predictions
                if seed == 42:
                    pred_dir = os.path.join(PREDICTIONS_DIR, dataset, repr_name)
                    if os.path.exists(os.path.join(pred_dir, 'y_pred.npy')):
                        acc, f1 = get_metrics_from_predictions(dataset, repr_name)
                        print(f'  CACHED: {dataset}/{repr_name} seed=42 — Acc={acc:.4f} F1={f1:.4f}')
                    else:
                        print(f'  WARN: No predictions for {dataset}/{repr_name} seed=42')
                        continue
                else:
                    acc, f1 = run_training(dataset, repr_name, seed)
                    if acc is None:
                        print(f'  FAILED: {dataset}/{repr_name} seed={seed}')
                        continue
                
                rows.append({
                    'dataset': dataset,
                    'representation': repr_name,
                    'seed': seed,
                    'accuracy': round(acc, 4),
                    'f1_macro': round(f1, 4),
                })
    
    # Save CSV
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'result', 'multi_seed_results.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    fieldnames = ['dataset', 'representation', 'seed', 'accuracy', 'f1_macro']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    
    print(f'\nSaved: {csv_path}')
    print(f'Total experiments: {len(rows)}')
    
    # Summary
    print(f'\n{"Dataset":<12} {"Repr":<18} {"Seed":<6} {"Acc":<8} {"F1":<8}')
    print('-' * 55)
    for r in rows:
        print(f'{r["dataset"]:<12} {r["representation"]:<18} {r["seed"]:<6} {r["accuracy"]:<8.4f} {r["f1_macro"]:<8.4f}')


if __name__ == '__main__':
    main()
