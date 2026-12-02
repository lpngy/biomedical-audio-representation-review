# -*- coding: utf-8 -*-
"""
COUGHVID 下采样实验（审稿人问题 4：分离"规模效应"与"任务效应"）。

固定测试集（2K）与验证集（2K），仅改变训练集大小 [1K, 3K, 6K, 12K, 24K]，
用同一表征（默认 mel_spectrogram）训练，观察准确率随数据量的变化，
以证明三数据集间的性能差异主要来自"任务难度"而非"数据规模"。

用法:
  python scripts/subsample_coughvid.py --reps mel_spectrogram,mfcc --dry_run
  python scripts/subsample_coughvid.py
"""
import os, sys, io, json, subprocess, argparse, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = r'F:\biaudioexp'
DDIR = os.path.join(BASE, 'data', 'coughvid')
SIZES = [1000, 3000, 6000, 12000, 24000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', default='mel_spectrogram')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()
    reps = [r for r in args.reps.split(',') if r]

    df = pd.read_csv(os.path.join(DDIR, 'labels.csv'))
    # 固定 test/val（各 2K，分层）
    trainval, test = train_test_split(df, test_size=2000, stratify=df['label'], random_state=args.seed)
    # 留出 val=2K（从 trainval 中取，固定）
    pool, val = train_test_split(trainval, test_size=2000, stratify=trainval['label'], random_state=args.seed)
    val = val.copy(); val['split'] = 'val'
    test = test.copy(); test['split'] = 'test'

    out_dir = os.path.join(DDIR, 'subsample_folds')
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for size in SIZES:
        # 从 pool 中分层取 size 个训练样本
        if size >= len(pool):
            train = pool.copy()
        else:
            train, _ = train_test_split(pool, train_size=size, stratify=pool['label'],
                                        random_state=args.seed)
        train = train.copy(); train['split'] = 'train'
        labels_file = os.path.join(out_dir, f'train{size}_s{args.seed}.csv')
        pd.concat([train, val, test], ignore_index=True)[['filename', 'label', 'split']].to_csv(labels_file, index=False)
        print(f'[size={size}] train={len(train)} val={len(val)} test={len(test)} -> {labels_file}')

        for rep in reps:
            exp = f'coughvid_subsample_{size}_{rep}'
            res_json = os.path.join(BASE, 'logs', exp, 'results.json')
            if os.path.exists(res_json):
                with open(res_json) as f:
                    r = json.load(f)
                rows.append({'train_size': size, 'rep': rep,
                             'accuracy': r['test_metrics'].get('accuracy'),
                             'f1_macro': r['test_metrics'].get('f1_macro')})
                print(f'  [完成] {exp}')
                continue
            cmd = [sys.executable, os.path.join(BASE, 'train.py'),
                   '--dataset', 'coughvid', '--representation', rep,
                   '--labels_file', labels_file, '--exp_name', exp,
                   '--seed', str(args.seed), '--epochs', str(args.epochs),
                   '--mixed_precision', '--no_tensorboard']
            if args.dry_run:
                print('  DRY:', ' '.join(cmd))
                continue
            t0 = time.time()
            print(f'  [运行] {exp}')
            subprocess.run(cmd, cwd=BASE, capture_output=True, text=True,
                           encoding='utf-8', errors='replace')
            if os.path.exists(res_json):
                with open(res_json) as f:
                    r = json.load(f)
                rows.append({'train_size': size, 'rep': rep,
                             'accuracy': r['test_metrics'].get('accuracy'),
                             'f1_macro': r['test_metrics'].get('f1_macro')})
                print(f'  [完成] {exp} acc={r["test_metrics"].get("accuracy"):.4f} ({time.time()-t0:.0f}s)')

    if not args.dry_run and rows:
        res = pd.DataFrame(rows)
        out = os.path.join(BASE, 'result', 'coughvid_subsample.csv')
        res.to_csv(out, index=False)
        print('\n' + res.pivot_table(index='train_size', columns='rep',
                                      values='accuracy').round(4).to_string())
        print(f'\n已写入 {out}')
    print('DONE')


if __name__ == '__main__':
    main()
