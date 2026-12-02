"""
================================================================================
Main Training Script: 7 Representations x 3 Routes Comparison
================================================================================
Usage:
    # Route 1: Mel-spectrogram baseline
    python train.py --representation mel_spectrogram --dataset circor --epochs 100

    # Route 2: HuBERT transfer learning (frozen encoder)
    python train.py --representation hubert --dataset circor --freeze_encoder

    # Route 3: EnCodec Tokens (NOVEL - our contribution)
    python train.py --representation encodec_token --dataset circor --bandwidth 6.0

    # Run all 7 representations sequentially
    python train.py --run_all --dataset circor
================================================================================
"""

import os
import sys
import argparse
import json
import time
import platform
from datetime import datetime
from typing import Dict
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# Project modules
from features.audio_representations import RepresentationFactory
from models.classifiers import ModelFactory
from data.datasets import BiomedicalAudioDataset, create_dataloader, SpecAugment, BiomedicalAudioAugment, BiomedicalSpecAugment
from utils.metrics import compute_metrics, print_classification_report
from utils.early_stopping import EarlyStopping


def parse_args():
    parser = argparse.ArgumentParser(
        description="Biomedical Audio Deep Learning - 7 Representations x 3 Routes",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # Data
    parser.add_argument('--dataset', type=str, default='circor',
                        choices=['circor', 'icbhi', 'coughvid'], help='Dataset name')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Override data directory (default: ./data/<dataset>)')
    # Representation
    parser.add_argument('--representation', type=str, default='mel_spectrogram',
                        choices=RepresentationFactory.list_representations() + ['all'],
                        help='Audio representation type')
    parser.add_argument('--run_all', action='store_true',
                        help='Run all 7 representations sequentially')
    # Model
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--dropout', type=float, default=0.3)
    # SSL specific
    parser.add_argument('--freeze_encoder', action='store_true',
                        help='Freeze SSL encoder (recommended for small datasets)')
    parser.add_argument('--fine_tune_layers', type=int, default=2)
    # EnCodec specific
    parser.add_argument('--bandwidth', type=float, default=6.0,
                        help='EnCodec bandwidth in kbps (1.5/3.0/6.0/12.0/24.0)')
    parser.add_argument('--n_quantizers', type=int, default=None,
                        help='Override n_quantizers (default: auto from bandwidth)')
    # CodecTokenClassifier architecture (P0-B depth ablation)
    parser.add_argument('--encoder_layers', type=int, default=2,
                        help='Transformer layers in CodecTokenClassifier')
    parser.add_argument('--encoder_heads', type=int, default=4,
                        help='Transformer attention heads')
    parser.add_argument('--encoder_dim_feedforward', type=int, default=512,
                        help='Transformer FFN dimension')
    # Training
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader workers (default 0 for Windows compatibility)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mixed_precision', action='store_true',
                        help='Enable mixed precision training (faster on RTX 3080)')
    parser.add_argument('--early_stopping', type=int, default=20)
    parser.add_argument('--scheduler_patience', type=int, default=10)
    # Ablation overrides
    parser.add_argument('--sample_rate', type=int, default=None,
                        help='Override sample rate (default: 8000 from data_config)')
    parser.add_argument('--n_mels', type=int, default=None,
                        help='Override n_mels for mel_spectrogram/mfcc')
    parser.add_argument('--f_max', type=int, default=None,
                        help='Override f_max for mel_spectrogram/mfcc')
    # Augmentation control
    parser.add_argument('--aug_data', action='store_true', default=True,
                        help='Enable AudioAugment (noise) in dataset (default: True)')
    parser.add_argument('--no_aug_data', action='store_false', dest='aug_data',
                        help='Disable AudioAugment in dataset')
    parser.add_argument('--aug_spec', action='store_true', default=True,
                        help='Enable SpecAugment (time/freq masking) (default: True)')
    parser.add_argument('--no_aug_spec', action='store_false', dest='aug_spec',
                        help='Disable SpecAugment')
    parser.add_argument('--aug_bio', action='store_true', default=True,
                        help='Enable BiomedicalAudioAugment for raw_waveform (default: True)')
    parser.add_argument('--no_aug_bio', action='store_false', dest='aug_bio',
                        help='Disable BiomedicalAudioAugment')
    # Logging
    parser.add_argument('--exp_name', type=str, default=None)
    parser.add_argument('--labels_file', type=str, default=None,
                        help='Custom labels.csv (e.g. fold-specific split) overriding data_dir/labels.csv')
    parser.add_argument('--log_dir', type=str, default='./logs')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints')
    parser.add_argument('--no_tensorboard', action='store_true',
                        help='Disable tensorboard logging')
    parser.add_argument('--unified_head', action='store_true',
                        help='Use a shared lightweight Transformer head for all representations (fairness ablation)')
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def bandwidth_to_quantizers(bw: float) -> int:
    mapping = {1.5: 2, 3.0: 4, 6.0: 8, 12.0: 16, 24.0: 32}
    closest = min(mapping.keys(), key=lambda x: abs(x - bw))
    return mapping[closest]


def get_stft_params(sr: int, target_duration: float = 10.0):
    """Compute n_fft, hop_length for ~625 time frames."""
    if sr == 4000:
        return {'n_fft': 256, 'hop_length': 64}
    elif sr == 8000:
        return {'n_fft': 512, 'hop_length': 128}
    else:
        hop_length = int(sr * target_duration // 625)
        n_fft = hop_length * 4
        return {'n_fft': n_fft, 'hop_length': hop_length}


def get_data_config(dataset_name: str, sample_rate_override: int = None):
    configs = {
        'circor': {
            'data_dir': './data/physionet_circor_2016',
            'target_sr': sample_rate_override or 8000,
            'target_duration': 10.0,
            'n_classes': 2,
            'class_names': ['Normal', 'Abnormal']
        },
        'icbhi': {
            'data_dir': './data/icbhi_2017',
            'target_sr': sample_rate_override or 8000,
            'target_duration': 6.0,
            'n_classes': 4,
            'class_names': ['Normal', 'Wheeze', 'Crackle', 'Wheeze+Crackle']
        },
        'coughvid': {
            'data_dir': './data/coughvid',
            'target_sr': sample_rate_override or 8000,
            'target_duration': 5.0,
            'n_classes': 2,
            'class_names': ['non-cough', 'cough']
        }
    }
    return configs[dataset_name]


def create_feature_extractor(repr_name: str, args, data_cfg: dict):
    """Create feature extractor for the given representation."""
    if repr_name == 'raw_waveform':
        kwargs = {
            'target_sr': data_cfg['target_sr'],
            'target_duration': data_cfg['target_duration'],
        }
        return RepresentationFactory.create(repr_name, **kwargs)
    elif repr_name in ['mel_spectrogram', 'mfcc', 'cqt', 'wavelet']:
        stft = get_stft_params(data_cfg['target_sr'], data_cfg['target_duration'])
        kwargs = {
            'target_sr': data_cfg['target_sr'],
            'target_duration': data_cfg['target_duration'],
            'n_fft': stft['n_fft'],
            'hop_length': stft['hop_length'],
        }
        if repr_name == 'mel_spectrogram':
            if args.n_mels is not None:
                kwargs['n_mels'] = args.n_mels
            if args.f_max is not None:
                kwargs['f_max'] = args.f_max
        elif repr_name == 'mfcc':
            if args.n_mels is not None:
                kwargs['n_mels'] = args.n_mels
            if args.f_max is not None:
                kwargs['f_max'] = args.f_max
        return RepresentationFactory.create(repr_name, **kwargs)
    elif repr_name in ['wav2vec2', 'hubert']:
        kwargs = {
            'freeze_encoder': args.freeze_encoder,
            'fine_tune_layers': args.fine_tune_layers,
        }
        if args.unified_head:
            kwargs['aggregation'] = 'none'  # 帧级特征供统一头使用
        return RepresentationFactory.create(repr_name, **kwargs)
    elif repr_name == 'encodec_token':
        return RepresentationFactory.create(
            'encodec_token',
            bandwidth=args.bandwidth,
            n_quantizers=args.n_quantizers
        )


def create_classifier(repr_name: str, n_classes: int, dropout: float, args=None):
    """Create classifier for the given representation."""
    model_name, model_kwargs = ModelFactory.get_default_model_for_repr(repr_name, n_classes)
    model_kwargs['dropout'] = dropout
    if repr_name == 'encodec_token' and args is not None:
        n_q = bandwidth_to_quantizers(args.bandwidth) if args.n_quantizers is None else args.n_quantizers
        model_kwargs.update({
            'n_quantizers': n_q,
            'encoder_layers': args.encoder_layers,
            'encoder_heads': args.encoder_heads,
            'encoder_dim_feedforward': args.encoder_dim_feedforward,
        })
    return ModelFactory.create(model_name, **model_kwargs)


def create_optimizer(feature_extractor, classifier, args):
    """Create optimizer with parameter groups."""
    params = list(feature_extractor.parameters()) + list(classifier.parameters())
    pretrained, new = [], []
    for p in params:
        if p.requires_grad:
            (pretrained if hasattr(p, '_is_pretrained') else new).append(p)
    if pretrained and new:
        return optim.AdamW([
            {'params': pretrained, 'lr': args.lr * 0.1},
            {'params': new, 'lr': args.lr}
        ], weight_decay=args.weight_decay)
    return optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)


def extract_features(feat_ext, waveform, target_sr=8000):
    """Unified feature extraction with proper resampling."""
    cls_name = feat_ext.__class__.__name__
    if cls_name in ['Wav2Vec2FeatureExtractor', 'HuBERTFeatureExtractor']:
        if waveform.shape[-1] > 0:
            waveform = waveform.squeeze(1)
            resampler = torchaudio.transforms.Resample(target_sr, 16000).to(waveform.device)
            waveform_16k = resampler(waveform)
        else:
            waveform_16k = waveform
        return feat_ext(waveform_16k)
    elif cls_name == 'EnCodecTokenExtractor':
        return feat_ext(waveform, sr=target_sr)
    else:
        return feat_ext(waveform)


def to_frames(features, repr_name, token_embed=None):
    """把各表征输出转成帧级特征 (batch, n_frames, feat_dim)。"""
    if repr_name in ['mel_spectrogram', 'mfcc', 'cqt', 'wavelet']:
        return features.squeeze(1).transpose(1, 2).float()
    elif repr_name == 'raw_waveform':
        L = features.shape[-1]
        frame = 256
        T = max(1, L // frame)
        return features[:, :1, :T * frame].reshape(-1, T, frame).float()
    elif repr_name in ['wav2vec2', 'hubert']:
        return features.float()
    elif repr_name == 'encodec_token':
        return token_embed(features).sum(dim=1)
    return features.float()


UNIFIED_INPUT_DIM = {
    'raw_waveform': 256, 'mel_spectrogram': 64, 'mfcc': 40, 'cqt': 92,
    'wavelet': 64, 'wav2vec2': 768, 'hubert': 768, 'encodec_token': 64,
}


def train_epoch(feat_ext, clf, loader, optimizer, criterion, device, scaler=None, use_amp=False, spec_aug=None, bio_aug=None, repr_name=None, sr=8000, frame_fn=None):
    feat_ext.train()
    clf.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in loader:
        labels = batch['label'].to(device)
        optimizer.zero_grad()

        with autocast(device_type='cuda', enabled=use_amp):
            if 'tokens' in batch:
                features = batch['tokens'].to(device)
                if repr_name == 'encodec_token':
                    features = features.long()
            else:
                waveform = batch['waveform'].to(device)
                if bio_aug is not None and repr_name == 'raw_waveform':
                    waveform = bio_aug(waveform, sr=sr)
                features = extract_features(feat_ext, waveform, target_sr=sr)
                if torch.isnan(features).any():
                    print(f"  [WARN] NaN detected in {repr_name} features! Skipping batch.")
                    features = torch.nan_to_num(features, nan=0.0)
                if spec_aug is not None and repr_name in ['mel_spectrogram', 'mfcc', 'cqt', 'wavelet']:
                    features = spec_aug(features)
                if repr_name in ['wav2vec2', 'hubert']:
                    features = features.detach()
            if frame_fn is not None:
                features = frame_fn(features)
            logits = clf(features)
            loss = criterion(logits, labels)

        if use_amp and scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    metrics = compute_metrics(all_labels, all_preds)
    metrics['loss'] = total_loss / len(loader)
    return metrics


@torch.no_grad()
def validate(feat_ext, clf, loader, criterion, device, target_sr=8000, frame_fn=None):
    feat_ext.eval()
    clf.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for batch in loader:
        labels = batch['label'].to(device)
        if 'tokens' in batch:
            features = batch['tokens'].to(device)
            features = features.long()
        else:
            waveform = batch['waveform'].to(device)
            features = extract_features(feat_ext, waveform, target_sr=target_sr)
        if frame_fn is not None:
            features = frame_fn(features)
        logits = clf(features)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0) if all_probs else np.array([])
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics['loss'] = total_loss / len(loader)
    return metrics, all_labels, all_preds


def train(args, repr_name: str) -> dict:
    print(f"\n{'='*60}")
    print(f" Training: {repr_name}")
    print(f" Dataset:  {args.dataset}")
    print(f" Device:   {args.device}")
    print(f"{'='*60}")

    set_seed(args.seed)
    device = torch.device(args.device)
    data_cfg = get_data_config(args.dataset, sample_rate_override=args.sample_rate)
    if args.data_dir:
        data_cfg['data_dir'] = args.data_dir

    # Check data exists
    labels_path = os.path.join(data_cfg['data_dir'], 'labels.csv')
    if not os.path.exists(labels_path):
        print(f"\n[ERROR] Dataset not found at: {data_cfg['data_dir']}")
        print(f"        Expected: {labels_path}")
        print(f"\n        Please prepare the dataset first:")
        print(f"        python scripts/prepare_datasets.py --dataset {args.dataset}")
        return {'representation': repr_name, 'error': f'Dataset not found: {data_cfg["data_dir"]}'}

    # Create datasets (use TokenDataset if precomputed cache exists)
    token_cache_dir = None
    if repr_name == 'encodec_token':
        bw_dir = f'tokens_bw{args.bandwidth}'
        test_cache = os.path.join(data_cfg['data_dir'], bw_dir, 'train')
        if os.path.exists(test_cache):
            token_cache_dir = bw_dir

    labels_csv = args.labels_file if args.labels_file else os.path.join(data_cfg['data_dir'], 'labels.csv')
    if token_cache_dir:
        from data.token_dataset import TokenDataset
        cache_base = os.path.join(data_cfg['data_dir'], token_cache_dir)
        train_ds = TokenDataset(labels_csv, cache_base, 'train', bandwidth=args.bandwidth)
        val_ds = TokenDataset(labels_csv, cache_base, 'val', bandwidth=args.bandwidth)
        test_ds = TokenDataset(labels_csv, cache_base, 'test', bandwidth=args.bandwidth)
        print(f"  Using precomputed token cache: {cache_base}")
    else:
        use_aug = args.aug_data and repr_name in ['mel_spectrogram', 'mfcc', 'cqt', 'wavelet', 'raw_waveform']
        train_ds = BiomedicalAudioDataset(data_cfg['data_dir'], 'train',
                                           data_cfg['target_sr'], data_cfg['target_duration'],
                                           augment=use_aug, labels_file=labels_csv)
        val_ds = BiomedicalAudioDataset(data_cfg['data_dir'], 'val',
                                          data_cfg['target_sr'], data_cfg['target_duration'],
                                          labels_file=labels_csv)
        test_ds = BiomedicalAudioDataset(data_cfg['data_dir'], 'test',
                                           data_cfg['target_sr'], data_cfg['target_duration'],
                                           labels_file=labels_csv)

    if len(train_ds) == 0:
        return {'representation': repr_name, 'error': 'No training samples found'}

    train_loader = create_dataloader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = create_dataloader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = create_dataloader(test_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Create models
    feat_ext = create_feature_extractor(repr_name, args, data_cfg).to(device)
    token_embed = None
    frame_fn = None
    if args.unified_head:
        from models.classifiers import UnifiedTransformerHead
        input_dim = UNIFIED_INPUT_DIM[repr_name]
        if repr_name == 'encodec_token':
            token_embed = nn.Embedding(1025, input_dim).to(device)
        clf = UnifiedTransformerHead(input_dim, data_cfg['n_classes']).to(device)
        frame_fn = lambda f: to_frames(f, repr_name, token_embed)
    else:
        clf = create_classifier(repr_name, data_cfg['n_classes'], args.dropout, args).to(device)

    # Data augmentation
    bio_aug = BiomedicalAudioAugment(p=0.5) if args.aug_bio else None
    spec_aug = BiomedicalSpecAugment(time_mask_param=20, freq_mask_param=5,
                                     n_time_masks=1, n_freq_masks=1, prob=0.5).to(device) if args.aug_spec else None

    # Optimizer with potential layer-wise LR for SSL
    if repr_name in ['wav2vec2', 'hubert']:
        ssl_params = []
        new_params = []
        for name, param in feat_ext.named_parameters():
            if param.requires_grad:
                if 'encoder' in name or 'feature_extractor' in name:
                    ssl_params.append(param)
                else:
                    new_params.append(param)
        for param in clf.parameters():
            if param.requires_grad:
                new_params.append(param)
        if ssl_params:
            optimizer = optim.AdamW([
                {'params': ssl_params, 'lr': 1e-5},
                {'params': new_params, 'lr': args.lr},
            ], weight_decay=args.weight_decay)
        else:
            optimizer = optim.AdamW(new_params, lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss()
    else:
        optimizer = optim.AdamW(
            list(feat_ext.parameters()) + list(clf.parameters()),
            lr=args.lr, weight_decay=args.weight_decay
        )
        # Class weights for imbalanced datasets
        if args.dataset == 'icbhi':
            all_labels = []
            for batch in train_loader:
                all_labels.extend(batch['label'].numpy())
            classes = np.unique(all_labels)
            weights = compute_class_weight('balanced', classes=classes, y=all_labels)
            class_weight = torch.tensor(weights, dtype=torch.float).to(device)
            criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=0.05)
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=args.scheduler_patience, factor=0.5
    )
    scaler = GradScaler('cuda') if args.mixed_precision else None
    early_stop = EarlyStopping(patience=args.early_stopping, mode='max')

    # Logging
    exp_name = args.exp_name or f"{args.dataset}_{repr_name}"
    log_dir = os.path.join(args.log_dir, exp_name)
    ckpt_dir = os.path.join(args.checkpoint_dir, exp_name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = None if args.no_tensorboard else SummaryWriter(log_dir)

    # Save config
    config = {**vars(args), 'representation': repr_name, 'n_classes': data_cfg['n_classes']}
    with open(os.path.join(log_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2, default=str)

    best_val_f1 = 0.0
    print(f"\n  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_m = train_epoch(feat_ext, clf, train_loader, optimizer, criterion, device, scaler, args.mixed_precision, spec_aug, bio_aug, repr_name, data_cfg['target_sr'], frame_fn)
        val_m, _, _ = validate(feat_ext, clf, val_loader, criterion, device, target_sr=data_cfg['target_sr'], frame_fn=frame_fn)
        scheduler.step(val_m['f1_macro'])

        if writer:
            for k, v in train_m.items():
                writer.add_scalar(f'train/{k}', v, epoch)
            for k, v in val_m.items():
                writer.add_scalar(f'val/{k}', v, epoch)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{args.epochs} | Loss T/V: {train_m['loss']:.4f}/{val_m['loss']:.4f} | "
                  f"F1: {val_m['f1_macro']:.4f} | Acc: {val_m['accuracy']:.4f} | "
                  f"{time.time()-epoch_start:.1f}s")

        if val_m['f1_macro'] > best_val_f1:
            best_val_f1 = val_m['f1_macro']
            torch.save({
                'epoch': epoch,
                'feature_extractor_state': feat_ext.state_dict(),
                'classifier_state': clf.state_dict(),
                'val_f1': best_val_f1,
                'config': config,
            }, os.path.join(ckpt_dir, 'best_model.pt'))

        if early_stop.step(val_m['f1_macro']):
            print(f"  Early stopping at epoch {epoch}")
            break

    # Test
    print(f"\n{'='*60}\n  Test Evaluation\n{'='*60}")
    ckpt = torch.load(os.path.join(ckpt_dir, 'best_model.pt'), map_location=device, weights_only=True)
    feat_ext.load_state_dict(ckpt['feature_extractor_state'])
    clf.load_state_dict(ckpt['classifier_state'])
    test_m, test_labels, test_preds = validate(feat_ext, clf, test_loader, criterion, device, target_sr=data_cfg['target_sr'], frame_fn=frame_fn)

    print(f"  Accuracy:  {test_m['accuracy']:.4f}")
    print(f"  F1 Macro:  {test_m['f1_macro']:.4f}")
    print(f"  Precision: {test_m['precision']:.4f}")
    print(f"  Recall:    {test_m['recall']:.4f}")
    print_classification_report(test_labels, test_preds, data_cfg['class_names'])

    results = {
        'representation': repr_name,
        'dataset': args.dataset,
        'test_metrics': {k: float(v) for k, v in test_m.items()},
        'best_val_f1': float(best_val_f1),
        'total_epochs': epoch,
        'class_names': data_cfg['class_names']
    }
    with open(os.path.join(log_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    if writer:
        writer.close()
    return results


def main():
    args = parse_args()
    representations = RepresentationFactory.list_representations() if args.run_all else [args.representation]
    all_results = []

    print(f"\n{'#'*60}")
    print(f"# Biomedical Audio Deep Learning Experiment")
    print(f"# Platform: {platform.system()} {platform.release()}")
    print(f"# PyTorch:  {torch.__version__}")
    print(f"# CUDA:     {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'})")
    print(f"{'#'*60}")

    for repr_name in representations:
        try:
            results = train(args, repr_name)
            all_results.append(results)
        except Exception as e:
            print(f"\n  [ERROR] {repr_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({'representation': repr_name, 'error': str(e)})

    # Summary
    if len(all_results) > 1:
        print(f"\n{'='*60}\n  COMPARISON SUMMARY\n{'='*60}")
        print(f"  {'Representation':<20} {'Accuracy':<10} {'F1 Macro':<10}")
        print(f"  {'-'*40}")
        for r in all_results:
            if 'test_metrics' in r:
                print(f"  {r['representation']:<20} {r['test_metrics']['accuracy']:<10.4f} {r['test_metrics']['f1_macro']:<10.4f}")
            else:
                print(f"  {r['representation']:<20} ERROR: {r.get('error', 'Unknown')}")
        with open(os.path.join(args.log_dir, f'{args.dataset}_comparison.json'), 'w') as f:
            json.dump(all_results, f, indent=2, default=str)


if __name__ == "__main__":
    main()
