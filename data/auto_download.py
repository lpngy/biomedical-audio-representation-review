"""
================================================================================
Dataset Auto-Download Module for Biomedical Audio Experiments
================================================================================
This module handles downloading and preparing datasets for experiments.

Supported datasets:
  - PhysioNet CirCor 2022 (Heart Sound) - CREDENTIALED access required
  - ICBHI 2017 (Respiratory Sound) - Manual download required

Usage:
    from data.auto_download import DatasetDownloader
    dd = DatasetDownloader('./data')
    dd.download_all()  # or dd.download_circor() / dd.download_icbhi()

Note: Most biomedical datasets require manual download due to:
  - PhysioNet credentialed access (CirCor)
  - Registration requirements (ICBHI)
  - Ethics/License agreements
================================================================================
"""

import os
import sys
import subprocess
import shutil
import zipfile
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional


class DatasetDownloader:
    """Handles dataset downloading and preparation."""

    DATASET_INFO = {
        'circor': {
            'name': 'PhysioNet CirCor 2022 (Heart Sound)',
            'url': 'https://physionet.org/content/circor-heart-sound/1.0.1/',
            'size': '~2.5 GB',
            'method': 'physionet_wget',  # Requires credentialed access
            'output_dir': 'circor_2022',
            'description': 'The CirCor DigiScope phonocardiogram dataset (heart sounds) used in the 2022 PhysioNet/CinC Challenge',
        },
        'icbhi': {
            'name': 'ICBHI 2017 (Respiratory Sound)',
            'url': 'https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge',
            'size': '~3.5 GB',
            'method': 'manual',  # Requires registration
            'output_dir': 'icbhi_2017',
            'description': 'International Conference on Biomedical Health Informatics 2017 respiratory sound database',
        }
    }

    def __init__(self, data_root: str = './data'):
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)

    def print_dataset_info(self, key: str):
        """Print information about a dataset."""
        info = self.DATASET_INFO[key]
        print(f"\n  Dataset: {info['name']}")
        print(f"  URL:     {info['url']}")
        print(f"  Size:    {info['size']}")
        print(f"  Method:  {info['method']}")
        print(f"  Desc:    {info['description']}")

    def download_circor(self) -> bool:
        """
        Download PhysioNet CirCor 2022 dataset.
        NOTE: Requires PhysioNet credentialed access (free account).
        """
        self.print_dataset_info('circor')
        output_dir = self.data_root / 'circor_raw'
        output_dir.mkdir(exist_ok=True)

        print(f"\n  [STEP 1] Register for PhysioNet account (if not already):")
        print(f"           https://physionet.org/register/")
        print(f"\n  [STEP 2] Request credentialed access for this dataset:")
        print(f"           https://physionet.org/settings/credentialing/")
        print(f"\n  [STEP 3] Download using one of these methods:")
        print(f"\n  Method A - wget (recommended):")
        print(f"     wget -r -N -c -np --user YOUR_USERNAME --ask-password")
        print(f"          https://physionet.org/files/circor-heart-sound/1.0.1/")
        print(f"\n  Method B - PhysioNet CLI:")
        print(f"     pip install physionet")
        print(f"     pn download circor-heart-sound/1.0.1 -o {output_dir}")
        print(f"\n  Method C - Direct (after credentialing):")
        print(f"     Visit: https://physionet.org/content/circor-heart-sound/1.0.1/")
        print(f"     Click 'Download the ZIP file'")
        print(f"     Extract to: {output_dir}")

        # Check if already downloaded
        if any(output_dir.iterdir()):
            print(f"\n  [INFO] Raw data already exists at {output_dir}")
            return True
        return False

    def download_icbhi(self) -> bool:
        """
        Download ICBHI 2017 dataset.
        NOTE: Requires registration on the ICBHI website.
        """
        self.print_dataset_info('icbhi')
        output_dir = self.data_root / 'icbhi_raw'
        output_dir.mkdir(exist_ok=True)

        print(f"\n  [STEP 1] Register on ICBHI website:")
        print(f"           https://bhichallenge.med.auth.gr/")
        print(f"\n  [STEP 2] Download the dataset:")
        print(f"     - Go to: https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge")
        print(f"     - Click 'Download the dataset'")
        print(f"     - You will receive a download link via email")
        print(f"\n  [STEP 3] Extract the downloaded archive to:")
        print(f"     {output_dir}")
        print(f"\n  Expected structure after extraction:")
        print(f"     {output_dir}/")
        print(f"       train_set/")
        print(f"         *.wav")
        print(f"         *.txt (annotations)")
        print(f"       test_set/")
        print(f"         *.wav")
        print(f"         *.txt (annotations)")
        print(f"       filenames.txt")

        # Check if already downloaded
        if any(output_dir.iterdir()):
            print(f"\n  [INFO] Raw data already exists at {output_dir}")
            return True
        return False

    def download_all(self):
        """Print download instructions for all datasets."""
        print("=" * 60)
        print(" Biomedical Audio Dataset Download Guide")
        print("=" * 60)
        print("\n  Most biomedical datasets require manual download due to")
        print("  ethics/licensing requirements. Please follow the")
        print("  instructions below for each dataset you need.")

        for key in self.DATASET_INFO:
            print(f"\n{'-'*60}")
            success = getattr(self, f'download_{key}')()

        print(f"\n{'='*60}")
        print(" After downloading, prepare the datasets:")
        print(f"   python scripts/prepare_datasets.py")
        print(f"{'='*60}")

    def check_prepared(self) -> dict:
        """Check which datasets are already prepared."""
        result = {}
        for key, info in self.DATASET_INFO.items():
            prepared_path = self.data_root / info['output_dir'] / 'labels.csv'
            raw_path = self.data_root / f'{key}_raw'
            result[key] = {
                'prepared': prepared_path.exists(),
                'raw_exists': raw_path.exists() and any(raw_path.iterdir()),
                'prepared_path': str(prepared_path),
                'raw_path': str(raw_path),
            }
        return result


def main():
    """CLI entry point for dataset download guide."""
    import argparse
    parser = argparse.ArgumentParser(description='Dataset download helper')
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--dataset', type=str, default='all',
                        choices=['all', 'circor', 'icbhi'])
    parser.add_argument('--check', action='store_true',
                        help='Check which datasets are prepared')
    args = parser.parse_args()

    dd = DatasetDownloader(args.data_root)

    if args.check:
        status = dd.check_prepared()
        print("\n  Dataset Status:")
        print(f"  {'Dataset':<15} {'Prepared':<12} {'Raw Exists':<12}")
        print(f"  {'-'*40}")
        for key, s in status.items():
            prep = "YES" if s['prepared'] else "NO"
            raw = "YES" if s['raw_exists'] else "NO"
            print(f"  {key:<15} {prep:<12} {raw:<12}")
        return

    if args.dataset == 'all':
        dd.download_all()
    else:
        getattr(dd, f'download_{args.dataset}')()


if __name__ == '__main__':
    main()
