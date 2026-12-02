# -*- coding: utf-8 -*-
"""
患者级 5 折交叉验证运行器（解决审稿人问题 1/2：数据泄漏 + 统计功效）。

对每个 (数据集, 表征, 折) 组合：
  1. 由 patient_folds.csv 生成折专属 labels.csv（test=当前折患者，其余按患者 80/20 切 train/val）
  2. 调用 train.py（子进程）训练并评估
  3. 汇总 results.json -> result/cv_results.csv（各折 + mean±std）

用法:
  python scripts/run_patient_cv.py --dry_run              # 仅打印命令
  python scripts/run_patient_cv.py --datasets circor,icbhi --reps mel_spectrogram --folds 0,1
  python scripts/run_patient_cv.py                        # 全量（3 数据集 x 7 表征 x 5 折 = 105 次）
"""
import os, sys, io, csv, json, subprocess, argparse, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE = r'F:\biaudioexp'
REPS = ['raw_waveform', 'mel_spectrogram', 'mfcc', 'cqt', 'wavelet', 'wav2vec2', 'hubert', 'encodec_token']
DATASETS = {
    'circor': 'data/physionet_circor_2016',
    'icbhi': 'data/icbhi_2017',
    'coughvid': 'data/coughvid',
}


def build_fold_labels(ddir, folds_csv, fold, seed):
    """生成折专属 labels.csv: [filename, label, split]"""
    df = pd.read_csv(folds_csv)  # filename, label, patient_id, fold
    out_dir = os.path.join(ddir, 'cv_folds')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'fold{fold}_s{seed}.csv')

    test = df[df['fold'] == fold].copy()
    rest = df[df['fold'] != fold].copy()
    # 剩余患者按 80/20 切 train/val（患者级 + 标签分层）
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(iter(sgkf.split(rest['filename'], rest['label'], rest['patient_id'])))
    rest = rest.copy()
    rest['split'] = 'train'
    rest.iloc[val_idx, rest.columns.get_loc('split')] = 'val'
    test = test.copy()
    test['split'] = 'test'
    full = pd.concat([rest, test], ignore_index=True)
    full[['filename', 'label', 'split']].to_csv(out, index=False)
    return out


def _row(ds, rep, fold, r):
    tm = r.get('test_metrics', {})
    return {
        'dataset': ds, 'representation': rep, 'fold': fold,
        'accuracy': tm.get('accuracy'),
        'balanced_accuracy': tm.get('balanced_accuracy'),
        'f1_macro': tm.get('f1_macro'),
        'f1_weighted': tm.get('f1_weighted'),
        'precision': tm.get('precision'),
        'recall': tm.get('recall'),
        'auc_roc': tm.get('auc_roc'),
    }


def _save_rows(rows):
    """增量保存进度到 cv_results.csv（每次调用覆盖写，随时可查看）。"""
    out_csv = os.path.join(BASE, 'result', 'cv_results.csv')
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--reps', default=','.join(REPS))
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--force', action='store_true', help='重跑已完成的组合')
    args = ap.parse_args()

    datasets = [d for d in args.datasets.split(',') if d]
    reps = [r for r in args.reps.split(',') if r]
    folds = [int(f) for f in args.folds.split(',') if f != '']

    rows = []
    total = len(datasets) * len(reps) * len(folds)
    done = 0
    print(f'# 计划: {len(datasets)} 数据集 x {len(reps)} 表征 x {len(folds)} 折 = {total} 次训练\n')

    for ds in datasets:
        ddir = os.path.join(BASE, DATASETS[ds])
        folds_csv = os.path.join(ddir, 'patient_folds.csv')
        if not os.path.exists(folds_csv):
            print(f'[跳过] {ds}: 缺 patient_folds.csv，请先运行 scripts/make_patient_folds.py')
            continue
        for fold in folds:
            labels_file = build_fold_labels(ddir, folds_csv, fold, args.seed)
            for rep in reps:
                exp = f'{ds}_{rep}_cv_fold{fold}_s{args.seed}'
                log_dir = os.path.join(BASE, 'logs', exp)
                res_json = os.path.join(log_dir, 'results.json')
                if os.path.exists(res_json) and not args.force:
                    with open(res_json) as f:
                        r = json.load(f)
                    rows.append(_row(ds, rep, fold, r))
                    _save_rows(rows)
                    done += 1
                    print(f'[完成] {exp}')
                    continue
                cmd = [
                    sys.executable, os.path.join(BASE, 'train.py'),
                    '--dataset', ds, '--representation', rep,
                    '--labels_file', labels_file,
                    '--exp_name', exp,
                    '--seed', str(args.seed),
                    '--epochs', str(args.epochs),
                    '--mixed_precision',
                    '--no_tensorboard',
                ]
                if args.dry_run:
                    print(' '.join(cmd))
                    continue
                t0 = time.time()
                print(f'\n[运行] {exp}')
                p = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace')
                if os.path.exists(res_json):
                    with open(res_json) as f:
                        r = json.load(f)
                    rows.append(_row(ds, rep, fold, r))
                    _save_rows(rows)
                    print(f'[完成] {exp} acc={r["test_metrics"].get("accuracy"):.4f} '
                          f'f1={r["test_metrics"].get("f1_macro"):.4f} ({time.time()-t0:.0f}s)')
                else:
                    # 记录失败，打印错误尾部
                    err_tail = (p.stderr or p.stdout or '')[-800:]
                    rows.append({'dataset': ds, 'representation': rep, 'fold': fold,
                                 'accuracy': None, 'f1_macro': None})
                    print(f'[失败] {exp}\n{err_tail}')

    # 汇总
    if not args.dry_run and rows:
        res_df = pd.DataFrame(rows)
        out_csv = os.path.join(BASE, 'result', 'cv_results.csv')
        res_df.to_csv(out_csv, index=False)
        print('\n' + '=' * 70)
        print('患者级 5 折 CV 汇总（mean ± std）:')
        print('=' * 70)
        agg = res_df.groupby(['dataset', 'representation']).agg(
            acc_mean=('accuracy', 'mean'), acc_std=('accuracy', 'std'),
            f1_mean=('f1_macro', 'mean'), f1_std=('f1_macro', 'std'))
        print(agg.round(4).to_string())
        print(f'\n已写入 {out_csv}')
    print('\nDONE')


if __name__ == '__main__':
    main()
