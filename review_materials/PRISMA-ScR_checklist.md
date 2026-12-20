# PRISMA-ScR Checklist

This scoping review follows the PRISMA extension for Scoping Reviews (PRISMA-ScR; Tricco et al., 2018).

| Item | Reported |
|---|---|
| Title | Identifies the report as a scoping review and includes a controlled benchmark |
| Abstract | Structured abstract with objectives, methods, and key results |
| Rationale | The need to map audio representation methods and the confounds in existing comparisons |
| Objectives | To map deep-learning studies that propose or compare audio representations for biomedical audio (heart, respiratory, cough) and to benchmark eight representations under a common protocol |
| Protocol | Not prospectively registered |
| Eligibility criteria | Deep-learning studies of biomedical audio classification that propose or compare a representation method; excluded reviews without quantitative results, animal/non-physiological audio, hardware-only systems, non-disease tasks, speech-only signals, and non-peer-reviewed theses |
| Information sources | Web of Science, IEEE Xplore, PubMed, OpenAlex, arXiv, CNKI (searched 11 December 2026); backward/forward citation chasing |
| Search | Full Boolean search strings in `search_log.md` |
| Selection of sources | Title/abstract screening and eligibility assessment (single reviewer; see manuscript Section 2) |
| Data charting | Standardized evidence table (`S4_evidence_table.csv`) |
| Data items | Representation family, specific representation, task, reported performance |
| Critical appraisal | Not performed (scoping review) |
| Synthesis | Narrative synthesis by family; counts by family, representation, and task (Table 4) |
| Flow of sources | Figure 1 (PRISMA-ScR flow diagram) |
| Characteristics of sources | Table 4 and Table S4 |
| Results of individual sources | Table S4 |
| Synthesis of results | Section 3 |
| Summary of evidence | Section 5 and Table 10 |
| Limitations | Section 4.5 |
| Conclusions | Section 5.1 |
| Funding | No external funding |

## Search strings

# 系统综述检索日志（Search Log）

> 每跑一个数据库，填一行。导出文件放到本目录 `raw_exports/`。
> 这是 PRISMA 的可复现证据，请如实记录。

## 已由 AI 运行（2026-12-11，真实 API）

| # | 数据库 | 检索式 | 日期 | 命中数 | 导出文件 |
|---|--------|--------|------|--------|----------|
| 1 | PubMed | 聚焦式（A AND B AND C，见下） | 2026-12-11 | **398** | `pubmed_focused.csv` |
| 2 | OpenAlex | 聚焦式（A AND B AND C） | 2026-12-11 | **1657** | `openalex_focused.csv` |
| 3 | arXiv | 简化式（见下） | 2026-12-11 | **240** | `arxiv_focused.csv` |

- 三库合计 **2295** 条，去重后 **1898** 条（`all_dedup.csv`）。
- 宽泛式（仅 A AND B）参考：PubMed **1707**、OpenAlex **5310**（更全面但筛选量大）。

### 检索式（聚焦式，A AND B AND C）
- A（生物医学音频）：`"heart sound" OR "heart sounds" OR phonocardiogram OR "cardiac sound" OR "cardiac sounds" OR "respiratory sound" OR "respiratory sounds" OR "lung sound" OR "lung sounds" OR "breath sound" OR cough OR auscultation OR "biomedical audio" OR "physiological audio"`
- B（深度学习）：`"deep learning" OR "neural network" OR "neural networks" OR convolutional OR CNN OR transformer OR "self-supervised" OR "representation learning" OR embedding`
- C（表征）：`representation OR spectrogram OR MFCC OR "mel spectrogram" OR wavelet OR "constant-Q" OR "constant Q" OR wav2vec OR HuBERT OR codec OR "discrete token"`

## 待用户手动运行（需机构权限）

| # | 数据库 | 检索式 | 日期 | 命中数 | 导出文件 |
|---|--------|--------|------|--------|----------|
| 4 | Web of Science | （粘贴实际检索式，见下方"给用户的检索式"） | | | wos.ris |
| 5 | IEEE Xplore | （同上） | | | ieee.ris |
| 6 | CNKI | （同上） | | | cnki.ris |

## 给用户的检索式

### Web of Science（TS=）
```
TS=(("heart sound*" OR phonocardiogram OR "cardiac sound*" OR "respiratory sound*" OR "lung sound*" OR "breath sound*" OR cough OR auscultation OR "biomedical audio" OR "physiological audio") AND ("deep learning" OR "neural network*" OR convolutional OR CNN OR transformer OR "self-supervised" OR "representation learning" OR embedding) AND (representation OR spectrogram OR MFCC OR "mel spectrogram" OR wavelet OR "constant-Q" OR wav2vec OR HuBERT OR codec OR "discrete token"))
```

### IEEE Xplore（Command Search / 高级检索，元数据）
```
("heart sound" OR phonocardiogram OR "cardiac sound" OR "respiratory sound" OR "lung sound" OR "breath sound" OR cough OR auscultation OR "biomedical audio" OR "physiological audio") AND ("deep learning" OR "neural network" OR convolutional OR CNN OR transformer OR "self-supervised" OR "representation learning" OR embedding) AND (representation OR spectrogram OR MFCC OR wavelet OR wav2vec OR HuBERT OR codec)
```

### CNKI（高级检索，主题）
- 行1 主题 = 心音 OR 呼吸音 OR 肺音 OR 咳嗽 OR 听诊 OR 生理音频
- 行2 主题 = 深度学习 OR 神经网络 OR 卷积 OR Transformer OR 自监督 OR 表征

## 导出格式建议
- 优先 **RIS / EndNote**（含 Abstract 字段）。
- 分批导出（每批 500–1000），合并后放入本目录。
- 文件名区分来源：`wos_part1.ris`、`ieee.ris`、`cnki.ris` 等。


## 合并结果（2026-12-11，真实）

| 库 | 记录数 |
|---|---|
| Web of Science | 645 |
| IEEE Xplore | 856 |
| CNKI（中文） | 509 |
| PubMed | 398 |
| OpenAlex | 1657 |
| arXiv | 240 |
| **合计** | **4305** |
| 去重后（DOI+标题） | **2894** |
| 去重删除 | 1411 |

- 合并文件：ll_sources_merged.csv
- 筛选表：screening_sheet.xlsx
- 说明：CNKI 仅取中文文献（外文文献与英文库重复，见 Methods）。
