# -*- coding: utf-8 -*-
"""
V6 实验重跑：
1. 重算 COUGHVID token 缓存（1.5/3.0/12.0 kbps，PAD=1024；6.0 已算）
2. 小波 COUGHVID 排查（降低学习率 1e-4）
3. EnCodec 带宽消融（1.5/3.0/6.0/12.0，PAD 修复）
4. EnCodec 深度消融（4 层 Transformer，PAD 修复）
"""
import sys, io, os, subprocess
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = r'F:\biaudioexp'


def run(cmd, tag):
    print(f'\n===== {tag} =====')
    print('CMD:', ' '.join(cmd))
    r = subprocess.run(cmd, cwd=BASE)
    print(f'===== {tag} 完成 (exit {r.returncode}) =====\n')


# 1. 重算 token 缓存（1.5/3.0/12.0）
run([sys.executable, 'scripts/reprecompute_tokens.py', '--bandwidths', '1.5,3.0,12.0'],
    '重算 token 1.5/3.0/12.0')

# 2. 小波 COUGHVID 排查（降低学习率）
run([sys.executable, 'train.py', '--dataset', 'coughvid', '--representation', 'wavelet',
     '--exp_name', 'coughvid_wavelet_lr1e4', '--seed', '42', '--epochs', '100', '--lr', '0.0001',
     '--mixed_precision', '--no_tensorboard'],
    '小波 COUGHVID 排查 (lr=1e-4)')

# 3. 带宽消融（6.0 已有 coughvid_encodec_padfix）
for bw, exp in [('1.5', 'coughvid_enc_bw1.5_pad'), ('3.0', 'coughvid_enc_bw3.0_pad'),
                ('12.0', 'coughvid_enc_bw12.0_pad')]:
    run([sys.executable, 'train.py', '--dataset', 'coughvid', '--representation', 'encodec_token',
         '--bandwidth', bw, '--exp_name', exp, '--seed', '42', '--epochs', '100',
         '--mixed_precision', '--no_tensorboard'],
        f'EnCodec 带宽 {bw} kbps')

# 4. 深度消融（4 层）
run([sys.executable, 'train.py', '--dataset', 'coughvid', '--representation', 'encodec_token',
     '--encoder_layers', '4', '--exp_name', 'coughvid_enc_depth4_pad', '--seed', '42', '--epochs', '100',
     '--mixed_precision', '--no_tensorboard'],
    'EnCodec 深度消融 (4 层)')

print('\n全部实验重跑完成')
