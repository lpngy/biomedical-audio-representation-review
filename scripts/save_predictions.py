"""
Task 1: Save predictions (y_pred, y_prob, y_true) for all 21 model-dataset combos.
"""
import os, sys, json, argparse, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from torch.utils.data import DataLoader
import torchaudio
import torchaudio.transforms as T
from features.audio_representations import RepresentationFactory
from models.classifiers import ModelFactory
from data.datasets import BiomedicalAudioDataset
from data.token_dataset import TokenDataset

warnings.filterwarnings('ignore', category=UserWarning)


# Mapping from checkpoint folder → dataset label
CHECKPOINT_MAP = {
    'r2_circor_raw':          ('circor', 'raw_waveform', {}),
    'r2_circor_mel':          ('circor', 'mel_spectrogram', {}),
    'r2_circor_mfcc':         ('circor', 'mfcc', {}),
    'r2_circor_cqt':          ('circor', 'cqt', {}),
    'r2_circor_wav2vec2':     ('circor', 'wav2vec2', {'freeze_encoder': True}),
    'r2_circor_hubert':       ('circor', 'hubert', {'freeze_encoder': True}),
    'r2_circor_encodec':      ('circor', 'encodec_token', {'bandwidth': 6.0, 'n_quantizers': 8}),

    'r2_icbhi_raw':           ('icbhi', 'raw_waveform', {}),
    'r2_icbhi_mel':           ('icbhi', 'mel_spectrogram', {}),
    'r2_icbhi_mfcc':          ('icbhi', 'mfcc', {}),
    'r2_icbhi_cqt':           ('icbhi', 'cqt', {}),
    'r2_icbhi_w2v2':          ('icbhi', 'wav2vec2', {'freeze_encoder': True}),
    'r2_icbhi_hubert':        ('icbhi', 'hubert', {'freeze_encoder': True}),
    'r2_icbhi_encodec':       ('icbhi', 'encodec_token', {'bandwidth': 6.0, 'n_quantizers': 8}),

    'r3_coughvid_raw':        ('coughvid', 'raw_waveform', {}),
    'r3_coughvid_mel':        ('coughvid', 'mel_spectrogram', {}),
    'r3_coughvid_mfcc':       ('coughvid', 'mfcc', {}),
    'r3_coughvid_cqt':        ('coughvid', 'cqt', {}),
    'r3_coughvid_w2v2':       ('coughvid', 'wav2vec2', {'freeze_encoder': True}),
    'r3_coughvid_hubert':     ('coughvid', 'hubert', {'freeze_encoder': True}),
    'r3_coughvid_encodec':    ('coughvid', 'encodec_token', {'bandwidth': 6.0, 'n_quantizers': 8}),
}

DS_CONFIG = {
    'circor': {
        'data_dir': './data/physionet_circor_2016',
        'target_sr': 8000, 'target_duration': 10.0, 'n_classes': 2,
    },
    'icbhi': {
        'data_dir': './data/icbhi_2017',
        'target_sr': 8000, 'target_duration': 6.0, 'n_classes': 4,
    },
    'coughvid': {
        'data_dir': './data/coughvid',
        'target_sr': 8000, 'target_duration': 5.0, 'n_classes': 2,
    },
}


def extract_features(feat_ext, waveform, target_sr=8000, repr_name='mel_spectrogram'):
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


def get_stft_params(sr, target_duration):
    """Match train.py logic: ~625 time frames for mel/mfcc, ~369 for CQT."""
    if sr == 4000:
        return {'n_fft': 256, 'hop_length': 64}
    elif sr == 8000:
        return {'n_fft': 512, 'hop_length': 128}
    else:
        hop_length = int(sr * target_duration // 625)
        n_fft = hop_length * 4
        return {'n_fft': n_fft, 'hop_length': hop_length}


def create_feat_ext(repr_name, dsc, ckpt_extra):
    stft = get_stft_params(dsc['target_sr'], dsc['target_duration'])
    if repr_name == 'raw_waveform':
        return RepresentationFactory.create('raw_waveform',
            target_sr=dsc['target_sr'], target_duration=dsc['target_duration'])
    elif repr_name == 'mel_spectrogram':
        return RepresentationFactory.create('mel_spectrogram',
            target_sr=dsc['target_sr'], target_duration=dsc['target_duration'],
            n_fft=stft['n_fft'], hop_length=stft['hop_length'])
    elif repr_name == 'mfcc':
        return RepresentationFactory.create('mfcc',
            target_sr=dsc['target_sr'], target_duration=dsc['target_duration'],
            n_fft=stft['n_fft'], hop_length=stft['hop_length'])
    elif repr_name == 'cqt':
        return RepresentationFactory.create('cqt',
            target_sr=dsc['target_sr'], target_duration=dsc['target_duration'],
            n_fft=stft['n_fft'], hop_length=stft['hop_length'])
    elif repr_name == 'wav2vec2':
        return RepresentationFactory.create('wav2vec2',
            freeze_encoder=ckpt_extra.get('freeze_encoder', True))
    elif repr_name == 'hubert':
        return RepresentationFactory.create('hubert',
            freeze_encoder=ckpt_extra.get('freeze_encoder', True))
    elif repr_name == 'encodec_token':
        return RepresentationFactory.create('encodec_token',
            bandwidth=ckpt_extra.get('bandwidth', 6.0),
            n_quantizers=ckpt_extra.get('n_quantizers', 8))
    raise ValueError(f'Unknown repr: {repr_name}')


def create_clf(repr_name, n_classes, dropout=0.3, ckpt_extra=None):
    model_name, kwargs = ModelFactory.get_default_model_for_repr(repr_name, n_classes)
    kwargs['dropout'] = dropout
    if repr_name == 'encodec_token' and ckpt_extra:
        kwargs['n_quantizers'] = ckpt_extra.get('n_quantizers', 8)
        kwargs['encoder_layers'] = ckpt_extra.get('encoder_layers', 2)
        kwargs['encoder_heads'] = ckpt_extra.get('encoder_heads', 4)
        kwargs['encoder_dim_feedforward'] = ckpt_extra.get('encoder_dim_feedforward', 512)
    return ModelFactory.create(model_name, **kwargs)


@torch.no_grad()
def predict(feat_ext, clf, loader, device, target_sr, repr_name):
    feat_ext.eval()
    clf.eval()
    all_preds, all_labels, all_probs = [], [], []
    for batch in loader:
        labels = batch['label'].to(device)
        if 'tokens' in batch:
            features = batch['tokens'].to(device).long()
        else:
            waveform = batch['waveform'].to(device)
            features = extract_features(feat_ext, waveform, target_sr, repr_name)
        logits = clf(features)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
    all_probs = np.concatenate(all_probs, axis=0) if all_probs else np.array([])
    return np.array(all_preds), np.array(all_labels), all_probs


def save_one(ckpt_dir, save_dir, device):
    ckpt_path = os.path.join(ckpt_dir, 'best_model.pt')
    if not os.path.exists(ckpt_path):
        print(f'  SKIP: {ckpt_dir} — no best_model.pt')
        return False
    ckpt_name = os.path.basename(ckpt_dir)
    if ckpt_name not in CHECKPOINT_MAP:
        print(f'  SKIP: {ckpt_name} — not in map')
        return False

    ds_name, repr_name, extra = CHECKPOINT_MAP[ckpt_name]
    dsc = DS_CONFIG[ds_name]
    out_dir = os.path.join(save_dir, ds_name, repr_name)
    os.makedirs(out_dir, exist_ok=True)

    # Check if already saved
    if all(os.path.exists(os.path.join(out_dir, f)) for f in ['y_pred.npy', 'y_prob.npy', 'y_true.npy']):
        print(f'  EXISTS: {ds_name}/{repr_name}')
        return True

    print(f'  Processing: {ds_name}/{repr_name} ... ', end='', flush=True)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt['config']

    feat_ext = create_feat_ext(repr_name, dsc, extra).to(device)
    clf = create_clf(repr_name, dsc['n_classes'], cfg.get('dropout', 0.3), extra).to(device)

    # Route 1 extractors (raw, mel, mfcc, cqt) have no learnable params — skip load
    # Route 2 (wav2vec2, hubert) and Route 3 (encodec) may need state loading
    route1_reprs = {'raw_waveform', 'mel_spectrogram', 'mfcc', 'cqt'}
    if repr_name not in route1_reprs:
        feat_ext.load_state_dict(ckpt['feature_extractor_state'], strict=False)
    clf.load_state_dict(ckpt['classifier_state'])

    # For encodec_token: try token cache first, fall back to waveform
    use_token_cache = False
    if repr_name == 'encodec_token':
        bw_dir = f'tokens_bw{extra.get("bandwidth", 6.0)}'
        cache_base = os.path.join(dsc['data_dir'], bw_dir)
        if os.path.exists(os.path.join(cache_base, 'test')):
            use_token_cache = True

    if use_token_cache:
        labels_csv = os.path.join(dsc['data_dir'], 'labels.csv')
        test_ds = TokenDataset(labels_csv, cache_base, 'test', bandwidth=extra.get('bandwidth', 6.0))
    else:
        test_ds = BiomedicalAudioDataset(dsc['data_dir'], 'test', dsc['target_sr'], dsc['target_duration'])
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    y_pred, y_true, y_prob = predict(feat_ext, clf, test_loader, device, dsc['target_sr'], repr_name)
    np.save(os.path.join(out_dir, 'y_pred.npy'), y_pred)
    np.save(os.path.join(out_dir, 'y_prob.npy'), y_prob)
    np.save(os.path.join(out_dir, 'y_true.npy'), y_true)
    print(f'Done ({len(y_true)} samples)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_dir', default='./checkpoints')
    parser.add_argument('--save_dir', default='./predictions')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f'Saving predictions to: {args.save_dir}')
    print(f'Device: {device}')

    for ckpt_name in sorted(CHECKPOINT_MAP.keys()):
        ckpt_dir = os.path.join(args.checkpoint_dir, ckpt_name)
        save_one(ckpt_dir, args.save_dir, device)

    print(f'\nAll done. Predictions saved in {args.save_dir}/')
    print('Expected structure: predictions/{dataset}/{representation}/{y_pred,y_prob,y_true}.npy')


if __name__ == '__main__':
    main()
