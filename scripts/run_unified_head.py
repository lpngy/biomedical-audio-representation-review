# -*- coding: utf-8 -*-
"""统一轻量头补充实验：8 表征 × (CirCor/ICBHI 患者级5折 + COUGHVID 单划分)。"""
import sys, io, os, json, subprocess, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE = r'F:\biaudioexp'
REPS = ['raw_waveform', 'mel_spectrogram', 'mfcc', 'cqt', 'wavelet', 'wav2vec2', 'hubert', 'encodec_token']
DATASETS = {'circor': 'data/physionet_circor_2016', 'icbhi': 'data/icbhi_2017'}


def build_fold_labels(ddir, fold, seed):
    df = pd.read_csv(os.path.join(ddir, 'patient_folds.csv'))
    out_dir = os.path.join(ddir, 'cv_folds'); os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'fold{fold}_s{seed}.csv')
    test = df[df['fold'] == fold].copy()
    rest = df[df['fold'] != fold].copy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, va = next(iter(sgkf.split(rest['filename'], rest['label'], rest['patient_id'])))
    rest = rest.copy(); rest['split'] = 'train'
    rest.iloc[va, rest.columns.get_loc('split')] = 'val'
    test = test.copy(); test['split'] = 'test'
    pd.concat([rest, test], ignore_index=True)[['filename', 'label', 'split']].to_csv(out, index=False)
    return out


def run(cmd, exp):
    res_json = os.path.join(BASE, 'logs', exp, 'results.json')
    if os.path.exists(res_json):
        return json.load(open(res_json))['test_metrics']
    t0 = time.time()
    print(f'[运行] {exp}')
    subprocess.run(cmd, cwd=BASE, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if os.path.exists(res_json):
        m = json.load(open(res_json))['test_metrics']
        print(f'  [完成] acc={m["accuracy"]:.4f} f1={m["f1_macro"]:.4f} ({time.time()-t0:.0f}s)')
        return m
    print(f'  [失败] {exp}')
    return None


rows = []
# CirCor/ICBHI 5折
for ds, rel in DATASETS.items():
    ddir = os.path.join(BASE, rel)
    for fold in range(5):
        labels = build_fold_labels(ddir, fold, 42)
        for rep in REPS:
            exp = f'unified_{ds}_{rep}_fold{fold}'
            cmd = [sys.executable, os.path.join(BASE, 'train.py'),
                   '--dataset', ds, '--representation', rep,
                   '--labels_file', labels, '--exp_name', exp,
                   '--seed', '42', '--epochs', '100',
                   '--mixed_precision', '--no_tensorboard', '--unified_head']
            m = run(cmd, exp)
            if m:
                rows.append({'dataset': ds, 'representation': rep, 'fold': fold,
                             'accuracy': m['accuracy'], 'f1_macro': m['f1_macro']})

# COUGHVID 单划分
for rep in REPS:
    exp = f'unified_coughvid_{rep}'
    cmd = [sys.executable, os.path.join(BASE, 'train.py'),
           '--dataset', 'coughvid', '--representation', rep,
           '--exp_name', exp, '--seed', '42', '--epochs', '100',
           '--mixed_precision', '--no_tensorboard', '--unified_head']
    m = run(cmd, exp)
    if m:
        rows.append({'dataset': 'coughvid', 'representation': rep, 'fold': -1,
                     'accuracy': m['accuracy'], 'f1_macro': m['f1_macro']})

pd.DataFrame(rows).to_csv(os.path.join(BASE, 'result', 'unified_head_results.csv'), index=False)
print('\nDONE, 共', len(rows), '条')
