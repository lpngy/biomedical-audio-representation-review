"""
================================================================================
Evaluation Script for Biomedical Audio Classification Models
================================================================================
Usage:
    python evaluate.py --checkpoint ./checkpoints/circor_mel_spectrogram_*/best_model.pt --dataset circor
================================================================================
"""

import os
import argparse
import json
import torch
import numpy as np
from torch.utils.data import DataLoader

from features.audio_representations import RepresentationFactory
from models.classifiers import ModelFactory
from data.datasets import BiomedicalAudioDataset, create_dataloader
from utils.metrics import compute_metrics, print_classification_report


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--dataset', type=str, default='circor', choices=['circor', 'icbhi'])
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_predictions', action='store_true')
    return parser.parse_args()


def get_data_config(dataset_name):
    configs = {
        'circor': {'data_dir': './data/physionet_circor_2016', 'target_sr': 4000, 'target_duration': 10.0, 'n_classes': 2, 'class_names': ['Normal', 'Abnormal']},
        'icbhi': {'data_dir': './data/icbhi_2017', 'target_sr': 4000, 'target_duration': 6.0, 'n_classes': 4, 'class_names': ['Normal', 'Wheeze', 'Crackle', 'Wheeze+Crackle']},
    }
    return configs[dataset_name]


def main():
    args = parse_args()
    device = torch.device(args.device)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Infer representation from checkpoint path
    repr_candidates = RepresentationFactory.list_representations()
    repr_name = None
    for r in repr_candidates:
        if r in args.checkpoint:
            repr_name = r
            break
    if repr_name is None:
        raise ValueError(f"Cannot infer representation from checkpoint path: {args.checkpoint}")
    
    print(f"Evaluating: {repr_name}")
    
    # Data config
    data_cfg = get_data_config(args.dataset)
    if args.data_dir:
        data_cfg['data_dir'] = args.data_dir
    
    # Create dataset
    test_dataset = BiomedicalAudioDataset(
        data_dir=data_cfg['data_dir'],
        split='test',
        target_sr=data_cfg['target_sr'],
        target_duration=data_cfg['target_duration']
    )
    test_loader = create_dataloader(test_dataset, args.batch_size, shuffle=False)
    
    # Create model
    feature_extractor, classifier = create_model_from_checkpoint(args, repr_name, data_cfg, device)
    
    # Load weights
    feature_extractor.load_state_dict(checkpoint['feature_extractor_state'])
    classifier.load_state_dict(checkpoint['classifier_state'])
    
    # Evaluate
    criterion = torch.nn.CrossEntropyLoss()
    metrics, labels, preds = validate(feature_extractor, classifier, test_loader, criterion, device)
    
    print(f"\nTest Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
    print(f"  F1 Weighted: {metrics['f1_weighted']:.4f}")
    
    print_classification_report(labels, preds, data_cfg['class_names'])


def create_model_from_checkpoint(args, repr_name, data_cfg, device):
    """Create model matching checkpoint configuration."""
    route = RepresentationFactory.get_route(repr_name)
    
    if repr_name in ['raw_waveform', 'mel_spectrogram', 'mfcc', 'cqt']:
        feature_extractor = RepresentationFactory.create(
            repr_name, target_sr=data_cfg['target_sr'], target_duration=data_cfg['target_duration']
        )
    elif repr_name in ['wav2vec2', 'hubert']:
        feature_extractor = RepresentationFactory.create(repr_name, freeze_encoder=True)
    elif repr_name == 'encodec_token':
        feature_extractor = RepresentationFactory.create('encodec_token', bandwidth=6.0)
    
    model_name, model_kwargs = ModelFactory.get_default_model_for_repr(repr_name, data_cfg['n_classes'])
    classifier = ModelFactory.create(model_name, **model_kwargs)
    
    return feature_extractor.to(device), classifier.to(device)


def validate(feature_extractor, classifier, dataloader, criterion, device):
    """Validate model."""
    feature_extractor.eval()
    classifier.eval()
    
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for batch in dataloader:
            waveform = batch['waveform'].to(device)
            labels = batch['label'].to(device)
            
            if feature_extractor.__class__.__name__ in ['Wav2Vec2FeatureExtractor', 'HuBERTFeatureExtractor']:
                import torchaudio
                waveform_16k = torchaudio.transforms.Resample(4000, 16000)(waveform)
                features = feature_extractor(waveform_16k)
            elif feature_extractor.__class__.__name__ == 'EnCodecTokenExtractor':
                features = feature_extractor(waveform.unsqueeze(1), sr=4000)
            else:
                features = feature_extractor(waveform)
            
            logits = classifier(features)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics, all_labels, all_preds


if __name__ == "__main__":
    main()
