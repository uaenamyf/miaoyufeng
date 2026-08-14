# Deep Learning-Based Individual Voiceprint Recognition for the White-Headed Langur

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-orange)

This repository is the official implementation of the paper **"Deep Learning-Based Individual Voiceprint Recognition for the White-Headed Langur"**. It provides the complete source code for individual voiceprint recognition of the critically endangered white-headed langur (*Trachypithecus leucocephalus*) using deep learning, covering three complementary tasks:

1. **Closed-set individual identification** — an improved ResNet-50 architecture with hierarchical channel attention (SE + ECA) for identifying known individuals.
2. **Open-set detection of unknown individuals** — a centroid-distance-based method that rejects unfamiliar individuals instead of forcing them into known classes.
3. **PAM domain adaptation** — source-domain pretraining with target-domain self-distillation for passive acoustic monitoring (PAM) recordings.

## Repository Structure

This is the top-level repository, which organizes the codebase into three sub-repositories via git submodules:

| Submodule | Purpose |
|---|---|
| [`closed_set_identification/`](closed_set_identification) | Closed-set individual identification: model training, evaluation, and inference with multiple backbones (ResNet-50-SE-ECA, Campplus, ECAPA-TDNN, TDNN, Res2Net, ResNet-50-SE, ERes2Net, PANNS), three acoustic features (MelSpectrogram / FBank / MFCC), 5-fold cross-validation, and date-isolated temporal generalization experiments. |
| [`OpenSet-Research/`](OpenSet-Research) | Open-set detection of unknown individuals: centroid-distance-based knownness scoring, comparison against MSP / entropy / energy baselines, multi-scenario evaluation (matched-domain vs. PAM-domain unknowns), and threshold-sweep analyses (AUROC, AUPR-in/out, OSCR). |
| [`PAM-FineTurning-distill/`](PAM-FineTurning-distill) | PAM domain adaptation: source-domain pretraining followed by target-domain self-distillation (teacher–student), PAM fine-tuning under different data ratios, and catastrophic-forgetting analysis. |

## Getting Started

### Clone with submodules

```bash
git clone --recurse-submodules <repo-url>
cd miaoyufeng
```

If you already cloned without `--recurse-submodules`, run:

```bash
git submodule update --init --recursive
```

### Environment

Each sub-repository shares a common `macls` package (model zoo, trainer, predictor, featurizers). The dependencies are identical across sub-repositories:

```bash
conda create -n voiceprint python=3.8 -y
conda activate voiceprint
pip install torch torchaudio numpy scipy librosa matplotlib scikit-learn pyyaml loguru visualdl
```

## Usage

Each sub-repository contains its own README with detailed instructions:

- [closed_set_identification/README.md](closed_set_identification/README.md) — closed-set training, evaluation, and inference
- [OpenSet-Research/README.md](OpenSet-Research/README.md) — open-set detection experiments
- [PAM-FineTurning-distill/README.md](PAM-FineTurning-distill/README.md) — PAM domain adaptation and distillation

## License

This code is released for research and conservation purposes. Please cite the paper if you use this codebase in your work.

## Citation

```bibtex
@article{whiteheadedlangur_voiceprint,
  title   = {Deep Learning-Based Individual Voiceprint Recognition for the White-Headed Langur},
  author  = {},
  journal = {},
  year    = {}
}
```
