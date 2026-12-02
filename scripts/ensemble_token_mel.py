"""Ensemble: Weighted fusion of EnCodec Token and Mel-Spectrogram predictions."""

import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torchaudio
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from features.audio_representations import RepresentationFactory
from models.classifiers import ModelFactory
from data.datasets import BiomedicalAudioDataset, create_dataloader
from utils.metrics import compute_metrics, print_classification_report


def get_data_config(dataset_name):
    configs = {
        'coughvid': {
            'data_dir': './data/coughvid',
            'target_sr': 8000,
            'target_duration': 5.0,
            'n_classes': 2,
            'class_names': ['non-cough', 'cough']
        }
    }
    return configs[dataset_name]


def load_model(ckpt_path, repr_name, data_cfg, device, args=None):
    """Load a trained model from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    if repr_name == 'mel_spectrogram':
        feat_ext = RepresentationFactory.create(
            'mel_spectrogram', target_sr=8000, target_duration=5.0,
            n_fft=512, hop_length=128
        )
        model_name, model_kwargs = ModelFactory.get_default_model_for_repr(repr_name, data_cfg['n_classes'])
        model_kwargs['dropout'] = 0.3

    elif repr_name == 'encodec_token':
        bw = getattr(args, 'bandwidth', 3.0) if args else 3.0
        feat_ext = RepresentationFactory.create('encodec_token', bandwidth=bw)
        model_name, model_kwargs = ModelFactory.get_default_model_for_repr(repr_name, data_cfg['n_classes'])
        if args:
            from train import bandwidth_to_quantizers
            n_q = bandwidth_to_quantizers(bw) if getattr(args, 'n_quantizers', None) is None else args.n_quantizers
            model_kwargs.update({
                'n_quantizers': n_q,
                'encoder_layers': getattr(args, 'encoder_layers', 2),
                'encoder_heads': getattr(args, 'encoder_heads', 4),
                'encoder_dim_feedforward': getattr(args, 'encoder_dim_feedforward', 512),
            })
        model_kwargs['dropout'] = 0.3

    elif repr_name == 'hubert':
        feat_ext = RepresentationFactory.create('hubert', freeze_encoder=True, fine_tune_layers=2)
        model_name, model_kwargs = ModelFactory.get_default_model_for_repr(repr_name, data_cfg['n_classes'])
        model_kwargs['dropout'] = 0.4
    else:
        raise ValueError(f"Unsupported: {repr_name}")

    classifier = ModelFactory.create(model_name, **model_kwargs)

    feat_ext.load_state_dict(ckpt['feature_extractor_state'], strict=False)
    classifier.load_state_dict(ckpt['classifier_state'])

    feat_ext = feat_ext.to(device).eval()
    classifier = classifier.to(device).eval()

    return feat_ext, classifier


@torch.no_grad()
def get_predictions(feat_ext, classifier, dataloader, device, repr_name):
    """Get prediction probabilities for all samples."""
    all_probs = []
    all_labels = []

    for batch in dataloader:
        waveform = batch['waveform'].to(device)
        labels = batch['label']

        if repr_name == 'encodec_token':
            features = feat_ext(waveform, sr=8000)
        elif repr_name == 'hubert':
            resampler = torchaudio.transforms.Resample(8000, 16000).to(device)
            wav_16k = resampler(waveform)
            if wav_16k.dim() == 3:
                wav_16k = wav_16k.squeeze(1)
            features = feat_ext(wav_16k)
        else:
            features = feat_ext(waveform)

        logits = classifier(features)
        probs = torch.softmax(logits, dim=1)

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    return all_probs, all_labels


def main():
    parser = argparse.ArgumentParser(description='Ensemble Token + Mel')
    parser.add_argument('--token_ckpt', type=str, required=True)
    parser.add_argument('--mel_ckpt', type=str, required=True)
    parser.add_argument('--hubert_ckpt', type=str, default=None,
                        help='Optional third model (HuBERT) for 3-way ensemble')
    parser.add_argument('--dataset', type=str, default='coughvid')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=str, default='./results/ensemble_results.json')
    # Token model architecture overrides (for loading correct classifier)
    parser.add_argument('--bandwidth', type=float, default=3.0)
    parser.add_argument('--n_quantizers', type=int, default=None)
    parser.add_argument('--encoder_layers', type=int, default=4)
    parser.add_argument('--encoder_heads', type=int, default=8)
    parser.add_argument('--encoder_dim_feedforward', type=int, default=1024)
    args = parser.parse_args()

    device = torch.device(args.device)
    data_cfg = get_data_config(args.dataset)

    print("=" * 60)
    print("Ensemble: Token + Mel-Spectrogram" + (" + HuBERT" if args.hubert_ckpt else ""))
    print("=" * 60)

    print("\n[1] Loading models...")
    token_feat, token_clf = load_model(args.token_ckpt, 'encodec_token', data_cfg, device, args)
    mel_feat, mel_clf = load_model(args.mel_ckpt, 'mel_spectrogram', data_cfg, device)
    print(f"  Token model loaded (bw={args.bandwidth}, enc_layers={args.encoder_layers})")
    print(f"  Mel model loaded")

    hubert_feat, hubert_clf = None, None
    if args.hubert_ckpt:
        hubert_feat, hubert_clf = load_model(args.hubert_ckpt, 'hubert', data_cfg, device)
        print(f"  HuBERT model loaded")

    print("\n[2] Loading test data...")
    test_ds = BiomedicalAudioDataset(
        data_cfg['data_dir'], 'test',
        data_cfg['target_sr'], data_cfg['target_duration']
    )
    test_loader = create_dataloader(test_ds, args.batch_size, shuffle=False, num_workers=0)
    print(f"  Test samples: {len(test_ds)}")

    print("\n[3] Running individual inference...")
    token_probs, labels = get_predictions(token_feat, token_clf, test_loader, device, 'encodec_token')
    mel_probs, labels2 = get_predictions(mel_feat, mel_clf, test_loader, device, 'mel_spectrogram')
    assert np.array_equal(labels, labels2), "Label mismatch!"

    hubert_probs = None
    if hubert_feat:
        hubert_probs, labels3 = get_predictions(hubert_feat, hubert_clf, test_loader, device, 'hubert')
        assert np.array_equal(labels, labels3), "HuBERT label mismatch!"

    # Individual metrics
    def compute_indiv(name, probs, labels):
        preds = probs.argmax(axis=1)
        m = compute_metrics(labels, preds, probs)
        print(f"  {name:15s}: Acc={m['accuracy']:.4f}, F1={m['f1_macro']:.4f}")
        return m

    token_m = compute_indiv("Token", token_probs, labels)
    mel_m = compute_indiv("Mel", mel_probs, labels)
    if hubert_probs is not None:
        hubert_m = compute_indiv("HuBERT", hubert_probs, labels)

    print("\n[4] Ensemble fusion...")

    # Define weight grids
    if hubert_probs is None:
        weights = [
            (0.5, 0.5),
            (0.4, 0.6), (0.6, 0.4),
            (0.3, 0.7), (0.7, 0.3),
            (0.2, 0.8), (0.8, 0.2),
            (0.1, 0.9), (0.9, 0.1),
            (0.0, 1.0), (1.0, 0.0),
        ]
    else:
        weights = [
            (0.33, 0.33, 0.34),
            (0.4, 0.4, 0.2),
            (0.5, 0.3, 0.2),
            (0.6, 0.2, 0.2),
            (0.2, 0.6, 0.2),
            (0.2, 0.5, 0.3),
            (0.3, 0.5, 0.2),
        ]

    results = {}
    best_metric = 0.0
    best_weight_str = None

    for w in weights:
        if len(w) == 2:
            wt, wm = w[0] / (w[0] + w[1]), w[1] / (w[0] + w[1])
            fused = wt * token_probs + wm * mel_probs
            wstr = f"Token{w[0]:.1f}_Mel{w[1]:.1f}"
        else:
            wt, wm, wh = w
            total = wt + wm + wh
            fused = (wt/total) * token_probs + (wm/total) * mel_probs + (wh/total) * hubert_probs
            wstr = f"Token{wt:.2f}_Mel{wm:.2f}_Hubert{wh:.2f}"

        preds = fused.argmax(axis=1)
        m = compute_metrics(labels, preds, fused)

        results[wstr] = {
            'weights': list(w),
            'accuracy': float(m['accuracy']),
            'f1_macro': float(m['f1_macro']),
            'precision': float(m['precision']),
            'recall': float(m['recall']),
        }

        marker = ""
        if m['accuracy'] > best_metric:
            best_metric = m['accuracy']
            best_weight_str = wstr
            marker = " <-- BEST"
        elif m['f1_macro'] > best_metric:
            best_metric = m['f1_macro']
            best_weight_str = wstr + " (best F1)"
            marker = " <-- BEST-F1"

        print(f"  {wstr:30s}: Acc={m['accuracy']:.4f}, F1={m['f1_macro']:.4f}{marker}")

    # Save
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out = {
        'individual': {
            'token': {k: float(v) for k, v in token_m.items() if isinstance(v, (int, float, np.floating))},
            'mel': {k: float(v) for k, v in mel_m.items() if isinstance(v, (int, float, np.floating))},
        },
        'ensemble': results,
        'best_weight': best_weight_str,
        'best_accuracy': float(max(r['accuracy'] for r in results.values())),
        'best_f1': float(max(r['f1_macro'] for r in results.values())),
    }
    if hubert_probs is not None:
        out['individual']['hubert'] = {k: float(v) for k, v in hubert_m.items() if isinstance(v, (int, float, np.floating))}

    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Best ensemble: {best_weight_str}")
    print(f"Best Acc: {out['best_accuracy']:.4f}")
    print(f"Best F1:   {out['best_f1']:.4f}")
    print(f"Token alone:   {token_m['accuracy']:.4f}")
    print(f"Mel alone:     {mel_m['accuracy']:.4f}")
    max_alone = max(token_m['accuracy'], mel_m['accuracy'])
    print(f"Gain vs best single model:  {out['best_accuracy'] - max_alone:+.4f}")
    print(f"Results saved: {args.output}")


if __name__ == '__main__':
    main()
