"""
Convert COUGHVID .webm / .ogg files to 8kHz mono .wav.
Assumes data/coughvid/ contains mixed .webm, .wav, .ogg files.
Output: data/coughvid/audio/ as .wav.
"""

import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse

ffmpeg_bin = "ffmpeg"


def find_ffmpeg():
    for candidate in ["ffmpeg", r"C:\Users\Asus\AppData\Local\Temp\ffmpeg\ffmpeg-8.1.1-essentials_build\bin\ffmpeg.exe"]:
        try:
            subprocess.run([candidate, "-version"], capture_output=True, check=True)
            return candidate
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    raise FileNotFoundError("ffmpeg not found. Install ffmpeg or provide path.")


def convert_file(args):
    src_path, out_dir, ffmpeg = args
    basename = os.path.splitext(os.path.basename(src_path))[0]
    out_path = os.path.join(out_dir, f"{basename}.wav")
    if os.path.exists(out_path):
        return f"SKIP {basename} (exists)"
    try:
        cmd = [
            ffmpeg, "-y", "-i", src_path,
            "-ar", "8000", "-ac", "1", "-sample_fmt", "s16",
            out_path
        ]
        subprocess.run(cmd, capture_output=True, timeout=30, check=True)
        return f"OK   {basename}"
    except subprocess.TimeoutExpired:
        return f"FAIL {basename} (timeout)"
    except subprocess.CalledProcessError as e:
        return f"FAIL {basename} ({e.stderr.decode()[:60]})"


def main():
    parser = argparse.ArgumentParser(description="Convert webm/ogg to wav")
    parser.add_argument("--input_dir", default="./data/coughvid",
                        help="Directory containing .webm/.ogg files")
    parser.add_argument("--output_dir", default="./data/coughvid/audio",
                        help="Output directory for .wav files")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel workers")
    args = parser.parse_args()

    ffmpeg = find_ffmpeg()
    os.makedirs(args.output_dir, exist_ok=True)

    src_exts = (".webm", ".ogg", ".WebM", ".WEBM")
    files = [os.path.join(args.input_dir, f)
             for f in os.listdir(args.input_dir)
             if f.lower().endswith(src_exts)]
    print(f"Found {len(files)} files to convert")

    if not files:
        print("No files to convert.")
        return

    work = [(f, args.output_dir, ffmpeg) for f in files]
    ok = fail = skip = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(convert_file, w) for w in work]
        for future in as_completed(futures):
            msg = future.result()
            print(msg)
            if msg.startswith("OK"):
                ok += 1
            elif msg.startswith("SKIP"):
                skip += 1
            else:
                fail += 1

    print(f"\nDone: {ok} converted, {skip} skipped, {fail} failed")


if __name__ == "__main__":
    main()
