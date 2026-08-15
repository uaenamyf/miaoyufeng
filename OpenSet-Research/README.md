# Open-Set Research — Unknown Individual Detection for White-Headed Langur Voiceprints

This repository implements **open-set detection of unknown individuals** for the white-headed langur (*Trachypithecus leucocephalus*) voiceprint recognition framework, the second component of the paper *"Deep Learning-Based Individual Voiceprint Recognition for the White-Headed Langur"*.

In an open population, the model must reject unfamiliar (unknown) individuals rather than force them into known classes. This codebase provides:

- **Centroid-distance-based open-set detection** (primary method): a feature extractor trained on the known-class individuals maps spectrograms to an embedding space; per-class centroids are computed on training embeddings; the *knownness score* of a test sample is the negative minimum Euclidean distance to all known centroids. The decision threshold is set at the 5th percentile of known-class validation scores (≥95% known retention).
- Baselines for comparison: **MSP**, **entropy**, and **energy** scoring.
- Multi-scenario evaluation: unknown individuals from **matched-domain manual recordings** vs. **domain-shifted PAM recordings**, with PAM environmental noise as the out-of-domain negative set (entropic open-set loss, see `experiments/eos_core/`).
- Threshold-sweep analyses: **AUROC**, **AUPR-in / AUPR-out**, and **OSCR** (Open-Set Classification Rate).

## Repository Layout

```
├── create_data.py                    # 5-fold data split (fold0..fold4 + label_list)
├── train.py                          # Train open-set feature extractor
├── eval.py                           # Standard evaluation (loss/acc/F1)
├── infer.py                          # Single-audio inference
├── openset_mixed_experiment.py       # Unified open-set experiment (MSP/entropy/energy/centroid)
├── visualize_tsne.py                 # t-SNE embedding visualization
├── configs/                          # YAML configs (incl. resnet_50_SE_ECA_12class.yml)
├── macls/                            # Shared core library (trainer/predictor/models/featurizers)
├── docs/images/                      # Screenshots / logs
└── experiments/                      # Task-specific experiment pipelines
    ├── eos_core/                     # Core EOS (Entropic Open-Set) Loss implementation & shared infra
    ├── eos_include_unknown_raw/      # Unknown individuals included in training (leakage study, raw audio)
    ├── eos_pam_prototype/            # Prototype/separability analyses on PAM data
    └── only_12_known_raw/            # Train on 12 known classes only, raw audio (primary protocol)
```

> `dataset/`, `output/` and `log/` are generated locally at runtime and are excluded from version control (see `.gitignore`).
>
> **Pre-trained weights**: `experiments/only_12_known_raw/fold_0/models/` ships with two checkpoints — `ce_model.pth` (cross-entropy trained feature extractor) and `eos_model.pth` (entropic open-set fine-tuned) — so the open-set experiments can be reproduced without retraining. Weights for fold_1–fold_4 are excluded to keep the repository lightweight; run `run_cv.py` to generate them.

## Installation

```bash
conda create -n voiceprint python=3.8 -y
conda activate voiceprint
pip install torch torchaudio numpy scipy librosa matplotlib scikit-learn pyyaml loguru visualdl
```

## Usage

### 1. Prepare data (known classes)

The primary protocol trains the feature extractor **only on the known-class individuals**, completely withholding the unknown individuals from all training stages:

```bash
python create_data.py --audio_path dataset/audio --list_path dataset/fold
```

### 2. Train the open-set feature extractor

```bash
python train.py --configs configs/resnet_50_SE_ECA_12class.yml
```

### 3. Run the unified open-set experiment

```bash
python openset_mixed_experiment.py
```

This evaluates MSP / entropy / energy / centroid methods under a target known-class TPR of 0.95, computes AUROC/AUPR/OSCR, and saves results to `output/` (generated at runtime).

### 4. t-SNE visualization

```bash
python visualize_tsne.py --configs configs/resnet_50_SE_ECA_12class.yml --resume_model models/openset_12class/.../model.pth
```

## Citation

If you use this code, please cite the accompanying paper (see the top-level repository README).

## License

Released for research and conservation purposes.
