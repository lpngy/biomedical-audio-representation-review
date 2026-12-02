import torch, sys, time
sys.path.insert(0, '.')
from features.audio_representations import HuBERTFeatureExtractor
from data.datasets import BiomedicalAudioDataset, create_dataloader
from train import get_data_config, extract_features

cfg = get_data_config('coughvid')
ds = BiomedicalAudioDataset(cfg['data_dir'], 'train', cfg['target_sr'], cfg['target_duration'])
dl = create_dataloader(ds, batch_size=32, shuffle=False, num_workers=0)
batch = next(iter(dl))
wavshape = batch['waveform'].shape
print(f'Batch shape: {wavshape}')

ext = HuBERTFeatureExtractor(freeze_encoder=True).cuda()
wav = batch['waveform'].cuda()
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    for _ in range(5):
        feat = extract_features(ext, wav, target_sr=8000)
torch.cuda.synchronize()
t = (time.time() - t0) / 5
print(f'Forward: {t*1000:.1f}ms/batch')
batches = len(ds) // 32
print(f'Epoch time est: {t * batches / 60:.1f} min ({batches} batches)')
