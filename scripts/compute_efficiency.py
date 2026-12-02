"""
Task 3: Compute efficiency for all 7 representations.

Measures: parameter count, inference time, FLOPs, feature extraction time, storage.
"""
import os, sys, time, csv, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
import torchaudio
import torchaudio.transforms as T
from thop import profile, clever_format
from features.audio_representations import RepresentationFactory
from models.classifiers import ModelFactory

warnings.filterwarnings('ignore', category=UserWarning)
torch.backends.cudnn.deterministic = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SR_TARGET = 8000
DURATION = 5.0  # COUGHVID default
N_SAMPLES = int(SR_TARGET * DURATION)
BATCH_SIZE = 1
N_WARMUP = 50
N_ITER = 500


def get_stft_params(sr, duration):
    if sr == 4000:
        return {'n_fft': 256, 'hop_length': 64}
    elif sr == 8000:
        return {'n_fft': 512, 'hop_length': 128}
    else:
        hl = int(sr * duration // 625)
        return {'n_fft': hl * 4, 'hop_length': hl}


def create_feat_ext(repr_name, extra=None):
    stft = get_stft_params(SR_TARGET, DURATION)
    extra = extra or {}
    if repr_name == 'raw_waveform':
        return RepresentationFactory.create('raw_waveform',
            target_sr=SR_TARGET, target_duration=DURATION)
    elif repr_name == 'mel_spectrogram':
        return RepresentationFactory.create('mel_spectrogram',
            target_sr=SR_TARGET, target_duration=DURATION,
            n_fft=stft['n_fft'], hop_length=stft['hop_length'])
    elif repr_name == 'mfcc':
        return RepresentationFactory.create('mfcc',
            target_sr=SR_TARGET, target_duration=DURATION,
            n_fft=stft['n_fft'], hop_length=stft['hop_length'])
    elif repr_name == 'cqt':
        return RepresentationFactory.create('cqt',
            target_sr=SR_TARGET, target_duration=DURATION,
            n_fft=stft['n_fft'], hop_length=stft['hop_length'])
    elif repr_name == 'wavelet':
        return RepresentationFactory.create('wavelet',
            target_sr=SR_TARGET, target_duration=DURATION,
            n_fft=stft['n_fft'], hop_length=stft['hop_length'])
    elif repr_name == 'wav2vec2':
        return RepresentationFactory.create('wav2vec2', freeze_encoder=True)
    elif repr_name == 'hubert':
        return RepresentationFactory.create('hubert', freeze_encoder=True)
    elif repr_name == 'encodec_token':
        return RepresentationFactory.create('encodec_token',
            bandwidth=extra.get('bandwidth', 6.0),
            n_quantizers=extra.get('n_quantizers', 8))
    raise ValueError(f'Unknown: {repr_name}')


def create_clf(repr_name, n_classes=2, extra=None):
    model_name, kwargs = ModelFactory.get_default_model_for_repr(repr_name, n_classes)
    kwargs['dropout'] = 0.3
    extra = extra or {}
    if repr_name == 'encodec_token':
        kwargs['n_quantizers'] = extra.get('n_quantizers', 8)
        kwargs['encoder_layers'] = extra.get('encoder_layers', 2)
        kwargs['encoder_heads'] = extra.get('encoder_heads', 4)
        kwargs['encoder_dim_feedforward'] = extra.get('encoder_dim_feedforward', 512)
    return ModelFactory.create(model_name, **kwargs)


def measure_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_inference_time(model, dummy_input):
    model.eval()
    dummy = dummy_input.to(device)
    with torch.no_grad():
        for _ in range(N_WARMUP):
            _ = model(dummy)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(N_ITER):
            _ = model(dummy)
            torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / N_ITER * 1000  # ms
    return elapsed


def measure_flops(model, dummy_input):
    dummy = dummy_input.to(device)
    try:
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        return flops
    except Exception as e:
        return None


def measure_feat_ext_time(feat_ext, repr_name, waveform):
    """Time for feature extraction from raw audio to representation format."""
    feat_ext.eval()
    wav = waveform.to(device)
    with torch.no_grad():
        for _ in range(10):
            _ = extract_features(feat_ext, wav, repr_name)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(N_ITER):
            _ = extract_features(feat_ext, wav, repr_name)
            torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / N_ITER * 1000
    return elapsed


def extract_features(feat_ext, waveform, repr_name='mel_spectrogram'):
    """Match the train.py extract_features function."""
    cls_name = feat_ext.__class__.__name__
    if cls_name in ['Wav2Vec2FeatureExtractor', 'HuBERTFeatureExtractor']:
        if waveform.shape[-1] > 0:
            wav = waveform.squeeze(1) if waveform.ndim == 3 else waveform
            resampler = torchaudio.transforms.Resample(SR_TARGET, 16000).to(waveform.device)
            wav_16k = resampler(wav)
        else:
            wav_16k = waveform
        return feat_ext(wav_16k)
    elif cls_name == 'EnCodecTokenExtractor':
        return feat_ext(waveform, sr=SR_TARGET)
    else:
        return feat_ext(waveform)


def get_storage_info(repr_name, feat_ext):
    """Compute storage size per sample."""
    wav = torch.randn(BATCH_SIZE, 1, N_SAMPLES)
    with torch.no_grad():
        wav = wav.to(device)
        features = extract_features(feat_ext, wav, repr_name)
    
    if isinstance(features, torch.Tensor):
        # Use float16 for disk estimate (except tokens which are int)
        if repr_name == 'encodec_token':
            bytes_per_element = 2  # int16 tokens
            size_bytes = features.numel() * bytes_per_element
        else:
            size_bytes = features.numel() * 4  # float32
    else:
        size_bytes = 0
    
    pcm_bytes = N_SAMPLES * 2  # 16-bit PCM
    ratio = pcm_bytes / max(size_bytes, 1)
    return size_bytes / 1024, ratio  # KB, compression ratio


def main():
    print(f'Compute Efficiency Measurement')
    print(f'Device: {device}')
    print(f'Sample rate: {SR_TARGET}, Duration: {DURATION}s, Samples: {N_SAMPLES}')
    print()
    
    reprs = ['raw_waveform', 'mel_spectrogram', 'mfcc', 'cqt', 'wavelet',
             'wav2vec2', 'hubert', 'encodec_token']
    
    # Dummy waveform for timing
    dummy_waveform = torch.randn(BATCH_SIZE, 1, N_SAMPLES)
    
    rows = []
    for repr_name in reprs:
        print(f'  Measuring: {repr_name} ... ', end='', flush=True)
        
        try:
            feat_ext = create_feat_ext(repr_name).to(device)
            clf = create_clf(repr_name).to(device)
            
            # 1. Parameters
            clf_params_t, clf_params_tr = measure_params(clf)
            fe_params_t, fe_params_tr = measure_params(feat_ext)
            total_params = clf_params_t + fe_params_t
            
            # 2. FLOPs for classifier
            # Determine dummy input shape
            with torch.no_grad():
                wav = dummy_waveform.to(device)
                dummy_features = extract_features(feat_ext, wav, repr_name)
            
            clf_input_shape = dummy_features.shape
            
            # FLOPs
            flops_val = measure_flops(clf, dummy_features)
            flops_str = clever_format(flops_val, '%.3f') if flops_val else 'N/A'
            
            # 3. Inference time (classifier only)
            inference_time = measure_inference_time(clf, dummy_features)
            
            # 4. Feature extraction time
            feat_time = measure_feat_ext_time(feat_ext, repr_name, dummy_waveform)
            
            # 5. Storage
            storage_kb, comp_ratio = get_storage_info(repr_name, feat_ext)
            
            rows.append({
                'representation': repr_name,
                'clf_params_M': f'{clf_params_t / 1e6:.2f}',
                'fe_params_M': f'{fe_params_t / 1e6:.2f}',
                'total_params_M': f'{total_params / 1e6:.2f}',
                'clf_input_shape': str(list(clf_input_shape)),
                'inference_time_ms': f'{inference_time:.3f}',
                'flops': flops_str,
                'feat_ext_time_ms': f'{feat_time:.3f}',
                'storage_KB': f'{storage_kb:.1f}',
                'compression_ratio': f'{comp_ratio:.1f}x',
            })
            
            print(f'{total_params/1e6:.2f}M params | inf {inference_time:.2f}ms | fe {feat_time:.2f}ms | {storage_kb:.0f}KB {comp_ratio:.1f}x')
            
            # Clean up
            del feat_ext, clf
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f'ERROR: {e}')
            import traceback; traceback.print_exc()
            continue
    
    # Save CSV
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'result', 'compute_efficiency.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    fieldnames = ['representation', 'total_params_M', 'clf_params_M', 'fe_params_M',
                  'clf_input_shape', 'inference_time_ms', 'flops',
                  'feat_ext_time_ms', 'storage_KB', 'compression_ratio']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    
    print(f'\nSaved: {csv_path}')
    print()
    
    # Print table
    print(f"{'Representation':<20} {'Params(M)':<10} {'Inf(ms)':<10} {'Feat(ms)':<10} {'FLOPs':<15} {'Stor(KB)':<10} {'Ratio':<8}")
    print('-' * 90)
    for r in rows:
        print(f"{r['representation']:<20} {r['total_params_M']:<10} {r['inference_time_ms']:<10} "
              f"{r['feat_ext_time_ms']:<10} {r['flops']:<15} {r['storage_KB']:<10} {r['compression_ratio']:<8}")


if __name__ == '__main__':
    main()
