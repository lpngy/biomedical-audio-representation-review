import sys; sys.path.insert(0, '.')
from train import get_data_config
from data.datasets import BiomedicalAudioDataset, create_dataloader

cfg = get_data_config('coughvid')
ds = BiomedicalAudioDataset(cfg['data_dir'], 'train', cfg['target_sr'], cfg['target_duration'])
print(f'Train samples: {len(ds)}, classes: {ds.n_classes}, mapping: {ds.label_to_idx}')
dl = create_dataloader(ds, batch_size=4, shuffle=False)
batch = next(iter(dl))
print(f'Batch waveform: {batch["waveform"].shape}')
print(f'Batch labels: {batch["label"]}')
