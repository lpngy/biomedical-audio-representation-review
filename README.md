# Audio Representation Methods for Biomedical Audio: A Scoping Review and Controlled Benchmark — Reproduction Code

This repository contains the code for the controlled comparison experiments reported in the manuscript
*"Audio Representation Methods for Biomedical Audio: A Scoping Review and Controlled Benchmark"*.

It trains and evaluates eight audio representation methods — Raw waveform, Mel-spectrogram, MFCC, CQT,
wavelet scalogram, wav2vec 2.0, HuBERT, and EnCodec discrete tokens — under a unified protocol on three
public biomedical audio benchmarks (CirCor 2022, ICBHI 2017, COUGHVID).

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and a CUDA-capable GPU. All experiments in the paper were run on a single NVIDIA RTX 3080 Ti (12 GB).

## Datasets

Download the three public benchmarks and place them under `data/` as described below (the code under `data/*.py` contains the dataset loaders; the raw audio is not included in this repository).

| Dataset | Source | Target directory |
|---|---|---|
| CirCor 2022 (heart sounds) | https://physionet.org/content/circor-heart-sound/ | `data/physionet_circor_2016/` |
| ICBHI 2017 (respiratory sounds) | https://bhichallenge.med.auth.gr/ | `data/icbhi_2017/` |
| COUGHVID (cough sounds) | https://coughvid.epfl.ch/ | `data/coughvid/` |

## Data preparation

```bash
python scripts/prepare_datasets.py --dataset circor
python scripts/prepare_datasets.py --dataset icbhi
python scripts/prepare_coughvid.py
python scripts/make_patient_folds.py          # patient-level 5-fold splits (CirCor / ICBHI)
python scripts/precompute_cqt.py              # optional: pre-compute CQT cache
python scripts/precompute_encodec_tokens.py   # optional: pre-compute EnCodec token cache
```

## Training

```bash
# Single run (e.g., Mel-spectrogram on COUGHVID)
python train.py --dataset coughvid --representation mel_spectrogram --exp_name coughvid_mel --seed 42

# Representations: raw_waveform | mel_spectrogram | mfcc | cqt | wavelet | wav2vec2 | hubert | encodec_token
# Datasets:       circor | icbhi | coughvid
```

## Reproducing the reported results

```bash
# Table 5 (main results) and Table S2 (balanced accuracy / AUC): patient-level 5-fold CV
python scripts/run_patient_cv.py

# Table 6 / Table S3 (shared lightweight Transformer head)
python scripts/run_unified_head.py

# COUGHVID multi-seed validation (Section 4.2)
python scripts/multi_seed_experiments.py
```

Per-run metrics (accuracy, macro-F1, balanced accuracy, AUC) are written to the experiment log directory; the aggregate mean ± standard deviation over the five patient-level folds is computed with `scripts`/aggregation as described in the manuscript.

## Notes

- CirCor uses the **clinical outcome** label (normal vs abnormal) as the binary target.
- ICBHI uses the four-class label (normal / crackle / wheeze / both) with class-balanced weighting.
- COUGHVID uses the cough/non-cough label derived from the dataset's built-in cough detector (`cough_detected` thresholded at 0.5).
- SSL backbones (wav2vec 2.0, HuBERT) and EnCodec are downloaded automatically from the HuggingFace Hub on first use.

## Review materials

Materials for the scoping review (search log, records, screening sheet, S4 evidence table, PRISMA-ScR checklist) are in [`review_materials/`](review_materials/).

## Citation

If you use this code, please cite the corresponding manuscript (details to be added upon publication).
