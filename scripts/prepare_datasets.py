"""
================================================================================
Dataset Preparation Script for Biomedical Audio Experiments
================================================================================
Downloads and prepares:
  1. PhysioNet CirCor 2016 (Heart Sound)
  2. ICBHI 2017 (Respiratory Sound)

Usage:
    python scripts/prepare_datasets.py --dataset circor --output_dir ./data
    python scripts/prepare_datasets.py --dataset icbhi --output_dir ./data
    python scripts/prepare_datasets.py --all --output_dir ./data
================================================================================
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def prepare_circor(data_dir: str):
    """
    Prepare PhysioNet CirCor 2016 dataset.
    
    Expected raw data structure (after manual download):
        circor_raw/
            training/
                *.wav
                *.txt (annotations)
    
    Download: https://physionet.org/content/circor-heart-sound/1.0.1/
    Requires PhysioNet account and credentialed access.
    """
    raw_dir = os.path.join(data_dir, "circor_raw")
    output_dir = os.path.join(data_dir, "physionet_circor_2016")
    
    if not os.path.exists(raw_dir):
        print(f"ERROR: Raw data not found at {raw_dir}")
        print("Please download CirCor 2016 from:")
        print("  https://physionet.org/content/circor-heart-sound/1.0.1/")
        print("  Use: wget -r -N -c -np --user YOUR_USER --ask-password \\")
        print("       https://physionet.org/files/circor-heart-sound/1.0.1/")
        return False
    
    os.makedirs(os.path.join(output_dir, "audio"), exist_ok=True)
    
    # Parse annotations and create labels.csv
    records = []
    
    # Search for annotation files
    import glob
    annotation_files = glob.glob(os.path.join(raw_dir, "**", "*.txt"), recursive=True)
    
    for ann_file in annotation_files:
        # Parse annotation (format varies, this is a template)
        # Expected: patient_id, recording_index, murmur label, etc.
        try:
            with open(ann_file, 'r') as f:
                lines = f.readlines()
            
            # Extract recording name
            recording_name = Path(ann_file).stem
            
            # Look for corresponding wav file
            wav_file = None
            for ext in ['.wav', '.WAV']:
                candidate = os.path.join(os.path.dirname(ann_file), recording_name + ext)
                if os.path.exists(candidate):
                    wav_file = candidate
                    break
            
            if wav_file is None:
                continue
            
            # Parse murmur label from annotation
            # This is a simplified parser - actual format may vary
            murmur = "Unknown"
            for line in lines:
                if 'Murmur' in line:
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        murmur = parts[2].strip()
                    break
            
            # Map to binary label
            if murmur in ['Present', 'present', '1', 'True']:
                label = "Abnormal"
            elif murmur in ['Absent', 'absent', '0', 'False', 'None']:
                label = "Normal"
            else:
                label = "Unknown"
            
            if label != "Unknown":
                records.append({
                    'filename': os.path.basename(wav_file),
                    'label': label,
                    'original_path': wav_file
                })
        except Exception as e:
            print(f"  Warning: Could not parse {ann_file}: {e}")
    
    if len(records) == 0:
        print("WARNING: No records found. Creating dummy labels.csv template.")
        # Create template
        template_df = pd.DataFrame({
            'filename': ['example_001.wav', 'example_002.wav'],
            'label': ['Normal', 'Abnormal'],
            'split': ['train', 'train']
        })
        template_df.to_csv(os.path.join(output_dir, "labels.csv"), index=False)
        print(f"  Template created at {output_dir}/labels.csv")
        print("  Please update with actual file names and labels")
        return True
    
    # Create DataFrame
    df = pd.DataFrame(records)
    
    # Split: 70% train, 15% val, 15% test
    train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)
    
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
    final_df = pd.concat([train_df, val_df, test_df])
    
    # Copy audio files
    import shutil
    for _, row in final_df.iterrows():
        src = row['original_path']
        dst = os.path.join(output_dir, "audio", row['filename'])
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
    
    # Save labels
    final_df[['filename', 'label', 'split']].to_csv(
        os.path.join(output_dir, "labels.csv"), index=False
    )
    
    print(f"CirCor 2016 prepared: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
    return True


def prepare_icbhi(data_dir: str):
    """
    Prepare ICBHI 2017 dataset.
    
    Expected raw data structure (after manual download):
        icbhi_raw/
            test_set/
                *.wav
                *.txt (annotations)
            train_set/
                *.wav
                *.txt (annotations)
    
    Download: https://bhichallenge.med.auth.gr/
    """
    raw_dir = os.path.join(data_dir, "icbhi_raw")
    output_dir = os.path.join(data_dir, "icbhi_2017")
    
    if not os.path.exists(raw_dir):
        print(f"ERROR: Raw data not found at {raw_dir}")
        print("Please download ICBHI 2017 from:")
        print("  https://bhichallenge.med.auth.gr/")
        return False
    
    os.makedirs(os.path.join(output_dir, "audio"), exist_ok=True)
    
    # Parse ICBHI annotations
    # Format: start_time end_time crackle wheeze
    records = []
    
    import glob
    for subset in ['train_set', 'test_set']:
        subset_dir = os.path.join(raw_dir, subset)
        if not os.path.exists(subset_dir):
            continue
        
        txt_files = glob.glob(os.path.join(subset_dir, "*.txt"))
        
        for txt_file in txt_files:
            recording_name = Path(txt_file).stem
            wav_file = os.path.join(subset_dir, recording_name + '.wav')
            
            if not os.path.exists(wav_file):
                continue
            
            # Parse annotation file
            has_crackle = 0
            has_wheeze = 0
            
            try:
                with open(txt_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split('\t')
                        if len(parts) >= 4:
                            has_crackle |= int(parts[2])
                            has_wheeze |= int(parts[3])
            except Exception as e:
                print(f"  Warning: Error parsing {txt_file}: {e}")
                continue
            
            # Map to 4-class label
            if has_crackle and has_wheeze:
                label = "Wheeze+Crackle"
            elif has_crackle:
                label = "Crackle"
            elif has_wheeze:
                label = "Wheeze"
            else:
                label = "Normal"
            
            records.append({
                'filename': recording_name + '.wav',
                'label': label,
                'original_path': wav_file,
                'subset': subset
            })
    
    if len(records) == 0:
        print("WARNING: No records found. Creating dummy labels.csv template.")
        template_df = pd.DataFrame({
            'filename': ['example_001.wav', 'example_002.wav'],
            'label': ['Normal', 'Wheeze'],
            'split': ['train', 'train']
        })
        template_df.to_csv(os.path.join(output_dir, "labels.csv"), index=False)
        print(f"  Template created at {output_dir}/labels.csv")
        return True
    
    df = pd.DataFrame(records)
    
    # Split using official train/test if available, otherwise random split
    if 'subset' in df.columns and set(df['subset'].unique()) >= {'train_set', 'test_set'}:
        train_df = df[df['subset'] == 'train_set'].copy()
        test_df = df[df['subset'] == 'test_set'].copy()
        
        # Further split train into train/val (80/20)
        train_df, val_df = train_test_split(
            train_df, test_size=0.2, stratify=train_df['label'], random_state=42
        )
    else:
        train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)
    
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
    final_df = pd.concat([train_df, val_df, test_df])
    
    # Copy audio files
    import shutil
    for _, row in final_df.iterrows():
        src = row['original_path']
        dst = os.path.join(output_dir, "audio", row['filename'])
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
    
    final_df[['filename', 'label', 'split']].to_csv(
        os.path.join(output_dir, "labels.csv"), index=False
    )
    
    print(f"ICBHI 2017 prepared: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
    print(f"  Class distribution: {final_df.groupby(['split', 'label']).size().unstack(fill_value=0)}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Prepare biomedical audio datasets")
    parser.add_argument('--dataset', type=str, choices=['circor', 'icbhi', 'all'], default='all')
    parser.add_argument('--output_dir', type=str, default='./data')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.dataset in ['circor', 'all']:
        print("\n" + "="*60)
        print("Preparing PhysioNet CirCor 2016 (Heart Sound)")
        print("="*60)
        prepare_circor(args.output_dir)
    
    if args.dataset in ['icbhi', 'all']:
        print("\n" + "="*60)
        print("Preparing ICBHI 2017 (Respiratory Sound)")
        print("="*60)
        prepare_icbhi(args.output_dir)
    
    print("\n" + "="*60)
    print("Dataset preparation complete!")
    print("="*60)
    print(f"\nData directory: {args.output_dir}")
    print("\nNext steps:")
    print("  1. Download datasets using links above (if not already done)")
    print("  2. Verify labels.csv in each dataset folder")
    print("  3. Run: python train.py --representation mel_spectrogram --dataset circor")


if __name__ == "__main__":
    main()
