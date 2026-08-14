# Closed-Set Identification — White-Headed Langur Individual Voiceprint Recognition

This repository implements **closed-set individual identification** for the white-headed langur (*Trachypithecus leucocephalus*), the first component of the paper *"Deep Learning-Based Individual Voiceprint Recognition for the White-Headed Langur"*.

The proposed **ResNet-50-SE-ECA** architecture integrates hierarchical channel attention:
- **Squeeze-and-Excitation (SE)** modules embedded in every residual bottleneck block for stage-wise global channel recalibration;
- **Efficient Channel Attention (ECA)** applied at the highest semantic layer for fine-grained local frequency calibration.

## Supported Models

- ResNet-50 / ResNet-50-SE / ResNet-50-ECA / **ResNet-50-SE-ECA** (proposed)
- ResNet-101 / ResNet-101-SE / ResNet-101-ECA
- ECAPA-TDNN, TDNN, Res2Net, ERes2Net, Campplus, PANNS, Simple-CNN

## Supported Features

- **MelSpectrogram** (best-performing)
- FBank
- MFCC

## Repository Layout

```
├── create_data.py                 # Generate train/test lists & label list (single split or 5-fold CV)
├── create_data_by_date_kfold.py   # Date-isolated (temporal) split by recording date
├── extract_features.py            # Pre-extract .npy features from audio lists
├── train.py                       # Train a model (single split or 5-fold CV)
├── eval.py                        # Evaluate a trained model (loss/acc/F1/recall + confusion matrix)
├── infer.py                       # Single-audio inference (label + confidence)
├── visualize_tsne.py              # t-SNE embedding visualization
├── visualize_mel_filterbank.py    # Mel/filter-bank feature visualization
├── configs/                       # YAML experiment configs (dataset/feature/model/optimizer/augmentation)
├── macls/                         # Core library: trainer, predictor, models, featurizers, losses
├── docs/images/                   # Screenshots / logs
└── tools/                         # Helper scripts (e.g., download_language_data.sh)
```

> `dataset/`, `models/`, `output/`, `log/` and `date_split/` are generated locally at runtime and are excluded from version control (see `.gitignore`).

## Installation

```bash
conda create -n voiceprint python=3.8 -y
conda activate voiceprint
pip install torch torchaudio numpy scipy librosa matplotlib scikit-learn pyyaml loguru visualdl
```

## Usage

### 1. Prepare data lists

Put audio files into `dataset/audio/<class_name>/` folders, then:

```bash
# Single split
python create_data.py --audio_path dataset/audio --list_path dataset/fold

# 5-fold cross-validation
python create_data.py --audio_path dataset/audio --list_path dataset/fold --kfold 5

# Date-isolated split (training and test dates never overlap)
python create_data_by_date_kfold.py --audio_path dataset/audio --list_path date_split/fold
```

### 2. (Optional) Pre-extract features

```bash
python extract_features.py --configs configs/resnet_50_SE_ECA.yml --save_dir dataset/features
```

### 3. Train

```bash
# Single split
python train.py --configs configs/resnet_50_SE_ECA.yml --n_folds 0

# 5-fold cross-validation (auto-aggregates per-fold results)
python train.py --configs configs/resnet_50_SE_ECA.yml --n_folds 5

# Train with pre-extracted features
python train.py --configs configs/resnet_50_SE_ECA.yml --use_features True --feat_type mel
```

Models are saved under `models/`, VisualDL logs under `log/`.

### 4. Evaluate

```bash
python eval.py --configs configs/resnet_50_SE_ECA.yml \
    --resume_model models/New/resnet_50_SE_ECA/Mel/fold4/resnet_50_SE_ECA_MelSpectrogram/best_model/model.pth
```

Outputs loss, accuracy, F1, recall, and a confusion matrix saved to `output/images/`.

### 5. Inference on a single audio

```bash
python infer.py --configs configs/resnet_50_SE_ECA.yml --audio_path <audio.wav> --model_path <model_dir>
```

### 6. Visualization

```bash
# t-SNE of learned embeddings
python visualize_tsne.py --configs configs/resnet_50_SE_ECA.yml --resume_model <model.pth>

# Compare filter-bank features across primate species
python visualize_mel_filterbank.py
```

## Citation

If you use this code, please cite the accompanying paper (see the top-level repository README).

## License

Released for research and conservation purposes.
