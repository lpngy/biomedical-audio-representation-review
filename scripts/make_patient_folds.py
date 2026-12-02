# -*- coding: utf-8 -*-
"""生成患者级 5 折划分（解决审稿人问题1：数据泄漏）。

- CirCor:  患者 = 文件名首段（13918_AV/MV/PV/TV -> 患者 13918）
- ICBHI:   患者 = 文件名首段（147_1b4_... -> 患者 147）
- COUGHVID: 每条 uuid 独立（无跨样本患者泄漏）

用 StratifiedGroupKFold 生成患者级 5 折，输出 patient_folds.csv
列: filename, label, patient_id, fold(0..4)
"""
import os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

BASE = r'F:\biaudioexp'
DATASETS = {
    'circor': 'data/physionet_circor_2016',
    'icbhi': 'data/icbhi_2017',
    'coughvid': 'data/coughvid',
}


def patient_of(ds, filename):
    stem = os.path.splitext(filename)[0]
    if ds == 'coughvid':
        return stem  # uuid 唯一
    return stem.split('_')[0]


def main():
    for ds, rel in DATASETS.items():
        ddir = os.path.join(BASE, rel)
        lp = os.path.join(ddir, 'labels.csv')
        df = pd.read_csv(lp)
        df['patient_id'] = df['filename'].apply(lambda f: patient_of(ds, f))
        n_patients = df['patient_id'].nunique()

        # 患者级 5 折（分组 + 按标签分层）
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        df['fold'] = -1
        X = df['filename']
        y = df['label']
        groups = df['patient_id']
        for fold, (_, test_idx) in enumerate(sgkf.split(X, y, groups)):
            df.loc[test_idx, 'fold'] = fold

        out = os.path.join(ddir, 'patient_folds.csv')
        df[['filename', 'label', 'patient_id', 'fold']].to_csv(out, index=False)

        # 泄漏检查：每个患者只出现在一个折
        per_patient_folds = df.groupby('patient_id')['fold'].nunique()
        leakage = (per_patient_folds > 1).sum()
        fold_sizes = df.groupby('fold').agg(samples=('filename', 'count'),
                                            patients=('patient_id', 'nunique'))
        print(f'\n=== {ds} ===')
        print(f'  样本 {len(df)} | 患者 {n_patients}')
        print(fold_sizes.to_string())
        print(f'  跨折患者泄漏数: {leakage} (应为 0)')
        print(f'  已写入 {out}')


if __name__ == '__main__':
    main()
