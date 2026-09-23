# 白头叶猴声学数据子集 / White-Headed Langur Acoustic Data Subset

## 数据集元数据 / Dataset Metadata

本说明提供 ISO 19115/19115-1 元数据中可由当前仓库确认的数据集识别、时间范围、数据类型及文件分发信息；不声称为完整或经认证的 ISO 元数据记录。

This description provides the dataset identification, temporal extent, data type, and file distribution information that can be verified from the current repository, following relevant ISO 19115/19115-1 metadata topics. It is not claimed to be a complete or certified ISO metadata record.

| 元数据项 | 当前记录 |
|---|---|
| 数据集名称 | 白头叶猴声学录音子集（PAM Langur Calls） |
| 主题物种 | 白头叶猴，*Trachypithecus leucocephalus* |
| 数据类型 | 人工数据 WAV；被动声学监测（PAM）MP3 |
| 文件数量 | 100 个音频文件：人工数据 80 条，PAM 20 条；见 `sample_manifest.csv` |
| PAM 时间范围 | PAM 文件名时间戳范围：2024-11-22 至 2025-01-30 |
| 分类 | 人工数据按原个体目录分类；PAM 按 `ns-2` 与 `zwy-5` 分类 |
| 完整性 | `sample_manifest.csv` 为每个文件提供来源、分类、格式、字节数和 SHA-256 |

| Metadata element | Current record |
|---|---|
| Dataset title | PAM Langur Calls: White-Headed Langur Acoustic Data Subset |
| Subject species | White-headed langur, *Trachypithecus leucocephalus* |
| Data type | Human-recorded WAV audio; passive acoustic monitoring (PAM) MP3 audio |
| File count | 100 audio files: 80 human-recorded and 20 PAM; see `sample_manifest.csv` |
| PAM temporal extent | PAM filename timestamp range: 2024-11-22 to 2025-01-30 |
| Classification | Human-recorded files are grouped by their original individual directory; PAM files by `ns-2` and `zwy-5` |
| Integrity | `sample_manifest.csv` records source, classification, format, byte size, and SHA-256 for each file |

## 内容与目录 / Contents and Layout

```text
github_data/
├── README.md
├── sample_manifest.csv
├── Manual/
│   └── <individual>/*.wav
├── PAM/
│   ├── ns-2/*.mp3
│   └── zwy-5/*.mp3
└── pam_langur_calls/  # previously present PAM subset; retained
```

人工数据从 `closed_set_identification/dataset/audio/` 的 14 个个体目录抽取，并按个体放在 `Manual/<individual>/`：10 个个体各 6 条，4 个个体各 5 条，共 80 条。PAM 数据从 `OpenSet-Research/dataset/PAM/ns-2/` 和 `zwy-5/` 抽取，各 10 条，分别放在 `PAM/ns-2/` 和 `PAM/zwy-5/`。抽样使用随机种子 `20260923`。文件名时间戳（若有）仅表示文件名中记录的时间。SHA-256 用于核验文件完整性。

Human-recorded files were sampled from the 14 individual directories in `closed_set_identification/dataset/audio/` and are grouped under `Manual/<individual>/`: 10 individuals have 6 files each and 4 have 5 files each (80 total). PAM files were sampled from `OpenSet-Research/dataset/PAM/ns-2/` and `zwy-5/`, with 10 files from each, stored under `PAM/ns-2/` and `PAM/zwy-5/`. Sampling used random seed `20260923`. Any filename timestamp represents only the time encoded in the filename. SHA-256 supports file-integrity checks.

## 方法与可重复性 / Methods and Reproducibility

此目录包含 80 条人工数据和 20 条 PAM 数据，不包含模型、训练/测试划分或分析结果。相关识别研究代码位于 `../closed_set_identification/`。其 README 列出了 MelSpectrogram、FBank、MFCC 特征，以及 ResNet、ECAPA-TDNN 等模型，并提供数据准备、训练、评估、推理和可视化命令。该代码库中的 `date_split/README.md` 记录了按采集日期划分的实验流程；其中报告的数据集为 14 类、13,748 个 WAV 文件，不是本目录的 100 条抽样数据。

This directory contains 80 human-recorded files and 20 PAM files; it does not include models, train/test splits, or analysis results. Related identification code is in `../closed_set_identification/`. Its README lists MelSpectrogram, FBank, and MFCC features, ResNet, ECAPA-TDNN, and other models, and commands for data preparation, training, evaluation, inference, and visualization. The codebase's `date_split/README.md` documents a date-isolated experiment on a dataset of 13,748 WAV files across 14 classes; those are not the 100 sampled files in this directory.

## FAIR 与生物多样性信息共享 / FAIR and Biodiversity Data Sharing

- **可查找（Findable）**：提供数据集名称、物种科学名、文件名时间戳和逐文件清单 `sample_manifest.csv`。
- **可访问（Accessible）**：音频文件和清单可通过当前仓库路径访问。
- **可互操作（Interoperable）**：清单采用 CSV，包含格式标识及 SHA-256 校验值。
- **可重用（Reusable）**：提供原目录标签、样本来源、文件校验值及相关研究代码入口。

- **Findable**: The dataset title, scientific name, filename timestamps, and file-level inventory in `sample_manifest.csv` support discovery.
- **Accessible**: Audio files and the inventory are accessible through the current repository paths.
- **Interoperable**: The CSV inventory provides format labels and SHA-256 checksums.
- **Reusable**: Original directory labels, sample provenance, file checksums, and a link to the related research code are provided.

该数据为野生动物声学观测数据，与《昆明—蒙特利尔全球生物多样性框架》所关注的生物多样性监测和知识共享主题相关。本仓库未将数据映射到具体框架指标或目标。

This is wildlife acoustic observation data and is relevant to the Kunming-Montreal Global Biodiversity Framework's themes of biodiversity monitoring and knowledge sharing. This repository does not map the data to a specific framework indicator or target.

## 校验 / Verification

在仓库根目录运行：

```bash
python -c 'import csv,hashlib,pathlib; root=pathlib.Path("github_data"); rows=list(csv.DictReader((root/"sample_manifest.csv").open())); bad=[r["relative_path"] for r in rows if not (root/r["relative_path"]).is_file() or (root/r["relative_path"]).stat().st_size!=int(r["size_bytes"]) or hashlib.sha256((root/r["relative_path"]).read_bytes()).hexdigest()!=r["sha256"]]; print("OK" if not bad else "CHECK FAILED: "+", ".join(bad))'
```

该命令根据清单中的路径核验每个样本文件是否存在、文件大小及 SHA-256。人工数据清单路径使用 `Manual/<个体>/`，PAM 清单路径使用 `PAM/<类别>/`。

This command verifies that each sample exists and that its byte size and SHA-256 match the manifest. Human-recorded paths use `Manual/<individual>/`; PAM paths use `PAM/<class>/`.
