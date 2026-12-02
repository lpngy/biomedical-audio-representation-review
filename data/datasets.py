"""
================================================================================
Dataset Loaders for Biomedical Audio Classification
================================================================================
Supports:
  - PhysioNet CirCor 2016 (Heart Sound / PCG)
  - ICBHI 2017 (Respiratory Sound / Lung Sound)

Unified interface for consistent data loading across datasets.
================================================================================
"""

import os
import torch
import torchaudio
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Callable, List
import glob
import warnings


class BiomedicalAudioDataset(Dataset):
    """
    Unified biomedical audio dataset.
    
    Expects data directory structure:
        data_dir/
            audio/          # .wav files
            labels.csv      # columns: [filename, label, split]
    
    Handles:
    - Resampling to target sample rate
    - Padding/truncation to target duration
    - Label encoding
    """
    def __init__(self,
                 data_dir: str,
                 split: str = "train",
                 target_sr: int = 4000,
                 target_duration: float = 6.0,
                 transform: Optional[Callable] = None,
                 label_column: str = "label",
                 file_column: str = "filename",
                 augment: bool = False,
                 labels_file: str = None):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.target_sr = target_sr
        self.target_samples = int(target_sr * target_duration)
        self.transform = transform
        self.label_column = label_column
        self.file_column = file_column
        self.augment = augment
        if augment:
            self.audio_aug = AudioAugment(noise_snr_db=(15, 30))
        
        # Load labels
        labels_path = labels_file if labels_file else os.path.join(data_dir, "labels.csv")
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"Labels file not found: {labels_path}")
        
        df = pd.read_csv(labels_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        
        if len(self.df) == 0:
            warnings.warn(f"No samples found for split='{split}'")
        
        # Encode labels
        self.label_to_idx = {label: idx for idx, label in enumerate(sorted(df[label_column].unique()))}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.n_classes = len(self.label_to_idx)
        
        print(f"[{split}] Loaded {len(self.df)} samples, {self.n_classes} classes")
        print(f"  Classes: {self.label_to_idx}")
    
    def __len__(self):
        return len(self.df)
    
    def _load_audio(self, filepath: str) -> Tuple[torch.Tensor, int]:
        """Load audio file with error handling."""
        try:
            waveform, sr = torchaudio.load(filepath)
            return waveform, sr
        except Exception as e:
            warnings.warn(f"Failed to load {filepath}: {e}")
            return torch.zeros(1, self.target_samples), self.target_sr
    
    def _resample(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """Resample to target sample rate."""
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(sr, self.target_sr)
            waveform = resampler(waveform)
        return waveform
    
    def _pad_or_truncate(self, waveform: torch.Tensor) -> torch.Tensor:
        """Pad or truncate to target length."""
        if waveform.shape[-1] > self.target_samples:
            # Truncate
            waveform = waveform[..., :self.target_samples]
        elif waveform.shape[-1] < self.target_samples:
            # Pad with repeat padding (better for periodic signals like heart sound)
            pad_len = self.target_samples - waveform.shape[-1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_len), mode='constant', value=0)
        return waveform
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filename = row[self.file_column]
        label = self.label_to_idx[row[self.label_column]]
        
        # Load audio
        filepath = os.path.join(self.data_dir, "audio", filename)
        waveform, sr = self._load_audio(filepath)
        
        # Preprocess
        waveform = self._resample(waveform, sr)
        waveform = self._pad_or_truncate(waveform)
        
        # Ensure mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Apply augment (waveform-level) for training
        if self.augment and self.split == 'train':
            waveform = self.audio_aug(waveform)

        # Apply transform
        if self.transform:
            waveform = self.transform(waveform)
        
        return {
            'waveform': waveform,  # (1, samples)
            'label': torch.tensor(label, dtype=torch.long),
            'filename': filename
        }


class CirCor2016Dataset(BiomedicalAudioDataset):
    """
    PhysioNet CirCor 2016 Dataset - Heart Sound Classification.
    
    Task: Detect heart murmurs from phonocardiogram (PCG) recordings.
    Classes: Normal, Murmur
    
    Download: https://physionet.org/content/circor-heart-sound/1.0.1/
    """
    def __init__(self,
                 data_dir: str = "./data/physionet_circor_2016",
                 split: str = "train",
                 target_sr: int = 4000,
                 target_duration: float = 10.0,
                 transform: Optional[Callable] = None):
        super().__init__(
            data_dir=data_dir,
            split=split,
            target_sr=target_sr,
            target_duration=target_duration,
            transform=transform,
            label_column="label",
            file_column="filename"
        )


class ICBHI2017Dataset(BiomedicalAudioDataset):
    """
    ICBHI 2017 Dataset - Respiratory Sound Classification.
    
    Task: Classify respiratory sounds (normal, wheeze, crackle, both).
    Classes: Normal, Wheeze, Crackle, Wheeze+Crackle
    
    Download: https://bhichallenge.med.auth.gr/
    """
    def __init__(self,
                 data_dir: str = "./data/icbhi_2017",
                 split: str = "train",
                 target_sr: int = 4000,
                 target_duration: float = 6.0,
                 transform: Optional[Callable] = None):
        super().__init__(
            data_dir=data_dir,
            split=split,
            target_sr=target_sr,
            target_duration=target_duration,
            transform=transform,
            label_column="label",
            file_column="filename"
        )


# ============================================================
# Data Augmentation
# ============================================================

class SpecAugment(torch.nn.Module):
    """
    SpecAugment: Time and Frequency masking for spectrograms.
    Reference: Park et al., "SpecAugment: A Simple Data Augmentation Method for ASR", 2019
    """
    def __init__(self,
                 time_mask_param: int = 40,
                 freq_mask_param: int = 10,
                 n_time_masks: int = 2,
                 n_freq_masks: int = 2):
        super().__init__()
        self.time_mask_param = time_mask_param
        self.freq_mask_param = freq_mask_param
        self.n_time_masks = n_time_masks
        self.n_freq_masks = n_freq_masks
    
    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spec: (..., freq, time)
        """
        spec = spec.clone()
        
        # Time masking
        for _ in range(self.n_time_masks):
            t = np.random.randint(0, self.time_mask_param + 1)
            t0 = np.random.randint(0, max(1, spec.shape[-1] - t))
            spec[..., t0:t0 + t] = 0
        
        # Frequency masking
        for _ in range(self.n_freq_masks):
            f = np.random.randint(0, self.freq_mask_param + 1)
            f0 = np.random.randint(0, max(1, spec.shape[-2] - f))
            spec[..., f0:f0 + f, :] = 0
        
        return spec


class AudioAugment(torch.nn.Module):
    """
    Waveform-level augmentation for raw audio.
    """
    def __init__(self,
                 noise_prob: float = 0.5,
                 noise_snr_db: Tuple[float, float] = (20, 40),
                 time_stretch_prob: float = 0.3,
                 time_stretch_rate: Tuple[float, float] = (0.9, 1.1)):
        super().__init__()
        self.noise_prob = noise_prob
        self.noise_snr_db = noise_snr_db
        self.time_stretch_prob = time_stretch_prob
        self.time_stretch_rate = time_stretch_rate
    
    def _add_noise(self, waveform: torch.Tensor) -> torch.Tensor:
        """Add random noise at specified SNR."""
        if np.random.rand() > self.noise_prob:
            return waveform
        
        snr_db = np.random.uniform(*self.noise_snr_db)
        signal_power = waveform.pow(2).mean()
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(waveform) * noise_power.sqrt()
        return waveform + noise
    
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (..., samples)
        """
        waveform = self._add_noise(waveform)
        return waveform


class BiomedicalAudioAugment(torch.nn.Module):
    """
    Domain-aware multi-strategy augmentation for physiological audio.
    
    Each augmentation is applied independently with moderate probability,
    preserving pathological features (crackles/murmurs) while simulating
    real-world recording variations.
    """
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p
    
    def forward(self, waveform: torch.Tensor, sr: int = 8000) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return waveform
        
        wav = waveform.clone()
        
        # 1. Gain variation (simulate recording volume differences)
        if torch.rand(1).item() < 0.3:
            gain = torch.FloatTensor(1).uniform_(0.8, 1.2).item()
            wav = wav * gain
        
        # 2. Mild additive noise (electronic stethoscope background)
        if torch.rand(1).item() < 0.5:
            snr_db = torch.FloatTensor(1).uniform_(20, 40).item()
            signal_power = wav.pow(2).mean()
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = torch.randn_like(wav) * noise_power.sqrt()
            wav = wav + noise
        
        # 3. Random time shift (simulate recording start offset)
        if torch.rand(1).item() < 0.3:
            shift = torch.randint(-sr // 10, sr // 10, (1,)).item()
            if shift > 0:
                wav = torch.nn.functional.pad(wav[:, :, :-shift], (shift, 0))
            elif shift < 0:
                wav = torch.nn.functional.pad(wav[:, :, -shift:], (0, -shift))
        
        return wav


class BiomedicalSpecAugment(torch.nn.Module):
    """
    Mild SpecAugment for physiological audio spectrograms.
    
    Smaller masks than standard SpecAugment to preserve subtle
    pathological features. Applied probabilistically.
    """
    def __init__(self,
                 time_mask_param: int = 20,
                 freq_mask_param: int = 5,
                 n_time_masks: int = 1,
                 n_freq_masks: int = 1,
                 prob: float = 0.5):
        super().__init__()
        self.time_mask_param = time_mask_param
        self.freq_mask_param = freq_mask_param
        self.n_time_masks = n_time_masks
        self.n_freq_masks = n_freq_masks
        self.prob = prob
    
    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        if np.random.rand() > self.prob:
            return spec
        spec = spec.clone()
        fill_val = spec.mean()
        n_freq, n_time = spec.shape[-2], spec.shape[-1]
        
        for _ in range(self.n_time_masks):
            max_t = min(self.time_mask_param, max(1, n_time // 4))
            if max_t > 0:
                t = np.random.randint(0, max_t + 1)
                t0 = np.random.randint(0, max(1, n_time - t))
                spec[..., t0:t0 + t] = fill_val
        
        for _ in range(self.n_freq_masks):
            max_f = min(self.freq_mask_param, max(1, n_freq // 4))
            if max_f > 0:
                f = np.random.randint(0, max_f + 1)
                f0 = np.random.randint(0, max(1, n_freq - f))
                spec[..., f0:f0 + f, :] = fill_val
        
        return spec


# ============================================================
# DataLoader Factory
# ============================================================

def create_dataloader(dataset: Dataset,
                      batch_size: int = 16,
                      shuffle: bool = True,
                      num_workers: int = 4) -> DataLoader:
    """Create a DataLoader with proper settings."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=shuffle  # Drop incomplete batches during training
    )


if __name__ == "__main__":
    print("=" * 60)
    print("Dataset Module - Test (requires downloaded data)")
    print("=" * 60)
    print("\nExpected data structure:")
    print("  ./data/physionet_circor_2016/")
    print("    audio/      - .wav files")
    print("    labels.csv  - columns: filename, label, split")
    print("\n  ./data/icbhi_2017/")
    print("    audio/      - .wav files")
    print("    labels.csv  - columns: filename, label, split")
    print("\nNote: Run prepare_datasets.py to download and prepare data")
    print("=" * 60)
