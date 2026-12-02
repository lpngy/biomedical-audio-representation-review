# -*- coding: utf-8 -*-
"""重算 EnCodec token 缓存（PAD=1024 而非 0，修复审稿人问题 6）。

用法:
  python scripts/reprecompute_tokens.py --bandwidths 6.0            # 主实验
  python scripts/reprecompute_tokens.py --bandwidths 1.5,3.0,6.0    # 含带宽消融
"""
import os, sys, io, shutil, argparse, subprocess
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = r'F:\biaudioexp'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bandwidths', default='6.0')
    ap.add_argument('--sr', type=int, default=8000)
    ap.add_argument('--duration', type=float, default=5.0)
    args = ap.parse_args()

    bws = [float(b) for b in args.bandwidths.split(',') if b]
    for bw in bws:
        cache = os.path.join(BASE, 'data', 'coughvid', f'tokens_bw{bw}')
        if os.path.isdir(cache):
            print(f'[删除旧缓存] {cache}')
            shutil.rmtree(cache)
        cmd = [
            sys.executable, os.path.join(BASE, 'scripts', 'precompute_encodec_tokens.py'),
            '--data_dir', os.path.join(BASE, 'data', 'coughvid'),
            '--output_dir', cache,
            '--bandwidth', str(bw),
            '--sr', str(args.sr),
            '--duration', str(args.duration),
            '--splits', 'train', 'val', 'test',
        ]
        print(f'[重算 bw={bw}] ' + ' '.join(cmd))
        subprocess.run(cmd, cwd=BASE)
    print('\nDONE')


if __name__ == '__main__':
    main()
