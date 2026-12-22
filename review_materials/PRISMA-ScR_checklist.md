# PRISMA-ScR Checklist

Manuscript: "Audio Representation Methods for Biomedical Audio: A Scoping Review and Controlled Benchmark" (Acoustics, MDPI)

This scoping review follows the PRISMA extension for Scoping Reviews (PRISMA-ScR; Tricco et al., 2018).

| Item | Reported |
|---|---|
| Title | Identifies the report as a scoping review and includes a controlled benchmark |
| Abstract | Structured abstract with objectives, methods, and key results |
| Rationale | The need to map audio representation methods and the confounds in existing comparisons |
| Objectives | To map deep-learning studies that propose or compare audio representations for biomedical audio (heart, respiratory, cough) and to benchmark eight representations under a common protocol |
| Protocol | Not prospectively registered |
| Eligibility criteria | Included: human biomedical audio (heart, respiratory, or cough sounds); a deep-learning classification study; proposes or compares an audio representation method. Excluded: reviews without quantitative results; not deep learning; animal-only/non-physiological audio; speech- or voice-only audio; non-disease tasks; hardware-only systems; non-peer-reviewed theses; out-of-scope audio (e.g., general audio pre-training); not addressing audio representation |
| Information sources | Web of Science, IEEE Xplore, PubMed, OpenAlex, arXiv, CNKI (searched 11 December 2026); backward and forward citation chasing from the 73 studies cited in an earlier narrative version of the review |
| Search | Full Boolean search strings in `search_log.md` (reproduced below) |
| Selection of sources | Keyword-assisted title/abstract screening, full-text eligibility assessment, and data charting by a single reviewer (M.L.); see manuscript Section 2 and Section 4.5 (Limitations) |
| Data charting | Standardized evidence table (`S4_evidence_table.csv`; Supplementary Table S4) |
| Data items | Representation family, specific representation, task, reported performance, reference number |
| Critical appraisal | Not performed (scoping review) |
| Synthesis | Narrative synthesis by family; counts by family, representation, and task (Table 4) |
| Flow of sources | Figure 1 (PRISMA-ScR flow diagram: 4305 identified, 1411 duplicates removed, 2894 screened, 2798 excluded, 96 database reports plus 19 citation-chasing records assessed for eligibility, 34 excluded, 81 included [68 database + 13 citation chasing]) |
| Characteristics of sources | Table 4 and Table S4 |
| Results of individual sources | Table S4 |
| Synthesis of results | Section 3 |
| Summary of evidence | Section 5 and Table 10 |
| Limitations | Section 4.5 |
| Conclusions | Section 5.1 |
| Funding | No external funding |

## Search strategies and records identified

| Database | Scope | Date | Records |
|---|---|---|---|
| Web of Science | English; 2015–2026 | 11 December 2026 | 645 |
| IEEE Xplore | English; 2015–2026 | 11 December 2026 | 856 |
| CNKI | Chinese-language; 2015–2026 | 11 December 2026 | 509 |
| PubMed | English; no lower date limit | 11 December 2026 | 398 |
| OpenAlex | English; title/abstract; no lower date limit | 11 December 2026 | 1657 |
| arXiv | Preprints; no lower date limit | 11 December 2026 | 240 |
| **Total** | | | **4305** |

Duplicates removed: 1411. Unique records screened: 2894. Full-text eligibility: 96 database reports + 19 citation-chasing records = 115; excluded 34; included 81 (68 database + 13 citation chasing).

### Search strings

Web of Science (TS=):
```
TS=(("heart sound*" OR phonocardiogram OR "cardiac sound*" OR "respiratory sound*" OR "lung sound*" OR "breath sound*" OR cough OR auscultation OR "biomedical audio" OR "physiological audio") AND ("deep learning" OR "neural network*" OR convolutional OR CNN OR transformer OR "self-supervised" OR "representation learning" OR embedding) AND (representation OR spectrogram OR MFCC OR "mel spectrogram" OR wavelet OR "constant-Q" OR wav2vec OR HuBERT OR codec OR "discrete token"))
```

IEEE Xplore (advanced search, metadata):
```
("heart sound" OR phonocardiogram OR "cardiac sound" OR "respiratory sound" OR "lung sound" OR "breath sound" OR cough OR auscultation OR "biomedical audio" OR "physiological audio") AND ("deep learning" OR "neural network" OR convolutional OR CNN OR transformer OR "self-supervised" OR "representation learning" OR embedding) AND (representation OR spectrogram OR MFCC OR wavelet OR wav2vec OR HuBERT OR codec)
```

CNKI (advanced search, topic):
- Line 1 (topic): 心音 OR 呼吸音 OR 肺音 OR 咳嗽 OR 听诊 OR 生理音频
- Line 2 (topic): 深度学习 OR 神经网络 OR 卷积 OR Transformer OR 自监督 OR 表征

PubMed / OpenAlex / arXiv (concept blocks, no lower date limit):
- A (biomedical audio): `"heart sound" OR "heart sounds" OR phonocardiogram OR "cardiac sound" OR "cardiac sounds" OR "respiratory sound" OR "respiratory sounds" OR "lung sound" OR "lung sounds" OR "breath sound" OR cough OR auscultation OR "biomedical audio" OR "physiological audio"`
- B (deep learning): `"deep learning" OR "neural network" OR "neural networks" OR convolutional OR CNN OR transformer OR "self-supervised" OR "representation learning" OR embedding`
- C (representation): `representation OR spectrogram OR MFCC OR "mel spectrogram" OR wavelet OR "constant-Q" OR "constant Q" OR wav2vec OR HuBERT OR codec OR "discrete token"`
- Query: A AND B AND C (arXiv used a simplified variant of the same concept blocks).
