"""
Direct runner for multi-seed experiments (seeds 123, 456).
Runs experiments sequentially. Fast tasks first.
"""
import os, sys, json, subprocess, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EXP_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'train.py')
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints')

# Order: fast first (ICBHI, CIRCOR), then slow (COUGHVID)
EXPERIMENTS = [
    # ICBHI (fast ~1-3 min each)
    ('icbhi', 'mfcc', 123), ('icbhi', 'mfcc', 456),
    ('icbhi', 'hubert', 123), ('icbhi', 'hubert', 456),
    ('icbhi', 'mel_spectrogram', 123), ('icbhi', 'mel_spectrogram', 456),
    # CIRCOR (~3-5 min each)
    ('circor', 'mel_spectrogram', 123), ('circor', 'mel_spectrogram', 456),
    ('circor', 'hubert', 123), ('circor', 'hubert', 456),
    ('circor', 'mfcc', 123), ('circor', 'mfcc', 456),
    # COUGHVID (~20-40 min each)
    ('coughvid', 'mfcc', 123), ('coughvid', 'mfcc', 456),
    ('coughvid', 'cqt', 123), ('coughvid', 'cqt', 456),
    ('coughvid', 'mel_spectrogram', 123), ('coughvid', 'mel_spectrogram', 456),
    ('coughvid', 'encodec_token', 123), ('coughvid', 'encodec_token', 456),
]


def run_one(dataset, repr_name, seed):
    exp_name = f'multiseed_{dataset}_{repr_name}_seed{seed}'
    log_path = os.path.join(LOG_DIR, exp_name, 'results.json')

    if os.path.exists(log_path):
        with open(log_path) as f:
            r = json.load(f)
        print(f'EXISTS: {exp_name} (Acc={r["test_metrics"]["accuracy"]:.4f})')
        return True

    print(f'START: {exp_name} @ {time.strftime("%H:%M")}')
    t0 = time.time()

    cmd = [
        sys.executable, EXP_SCRIPT,
        '--dataset', dataset,
        '--representation', repr_name,
        '--seed', str(seed),
        '--epochs', '100',
        '--mixed_precision',
        '--exp_name', exp_name,
        '--num_workers', '0',
    ]

    if dataset == 'coughvid':
        cmd.extend(['--batch_size', '32'])
    else:
        cmd.extend(['--batch_size', '16'])

    if repr_name in ('wav2vec2', 'hubert'):
        cmd.append('--freeze_encoder')
    if repr_name == 'encodec_token':
        cmd.extend(['--bandwidth', '6.0', '--n_quantizers', '8'])

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)

    elapsed = (time.time() - t0) / 60
    if result.returncode != 0:
        print(f'FAIL: {exp_name} ({elapsed:.1f}min)')
        with open(os.path.join(LOG_DIR, f'{exp_name}_error.log'), 'w') as f:
            f.write(result.stderr)
        return False

    if os.path.exists(log_path):
        with open(log_path) as f:
            r = json.load(f)
        print(f'DONE: {exp_name}: Acc={r["test_metrics"]["accuracy"]:.4f} ({elapsed:.1f}min)')
    else:
        print(f'DONE: {exp_name} (no results.json, {elapsed:.1f}min)')
    return True


def main():
    total = len(EXPERIMENTS)
    for i, (ds, rep, seed) in enumerate(EXPERIMENTS, 1):
        print(f'\n[{i}/{total}] ', end='')
        run_one(ds, rep, seed)

    # Collect results
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'result', 'multi_seed_results.csv')
    import csv
    rows = []
    # Add seed=42 from predictions
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    pred_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'predictions')
    required = {
        'coughvid': ['mfcc', 'cqt', 'mel_spectrogram', 'encodec_token'],
        'circor': ['mel_spectrogram', 'hubert', 'mfcc'],
        'icbhi': ['mfcc', 'hubert', 'mel_spectrogram'],
    }
    for ds in required:
        for rep in required[ds]:
            for seed in [42, 123, 456]:
                if seed == 42:
                    y_true = np.load(os.path.join(pred_dir, ds, rep, 'y_true.npy'))
                    y_pred = np.load(os.path.join(pred_dir, ds, rep, 'y_pred.npy'))
                else:
                    log_path = os.path.join(LOG_DIR, f'multiseed_{ds}_{rep}_seed{seed}', 'results.json')
                    if not os.path.exists(log_path):
                        continue
                    with open(log_path) as f:
                        r = json.load(f)
                    rows.append({
                        'dataset': ds, 'representation': rep, 'seed': seed,
                        'accuracy': round(r['test_metrics']['accuracy'], 4),
                        'f1_macro': round(r['test_metrics']['f1_macro'], 4),
                    })
                    continue

                acc = accuracy_score(y_true, y_pred)
                f1 = f1_score(y_true, y_pred, average='macro')
                rows.append({
                    'dataset': ds, 'representation': rep, 'seed': seed,
                    'accuracy': round(acc, 4), 'f1_macro': round(f1, 4),
                })

    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'representation', 'seed', 'accuracy', 'f1_macro'])
        w.writeheader()
        w.writerows(rows)

    print(f'\nSaved: {csv_path} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
