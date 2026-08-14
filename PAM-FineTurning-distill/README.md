# PAM Fine-Tuning with Distillation — White-Headed Langur Voiceprint Recognition

This repository implements **Passive Acoustic Monitoring (PAM) domain adaptation** for white-headed langur (*Trachypithecus leucocephalus*) individual voiceprint recognition, the third component of the paper *"Deep Learning-Based Individual Voiceprint Recognition for the White-Headed Langur"*.

## Background

A severe **domain shift** exists between high-quality manual directional recordings (WAV, near-field, controlled) used for model training and PAM field recordings (MP3, far-field, environmental noise). This repository implements a **source-domain pretraining + target-domain self-distillation** strategy:

1. A **teacher model** is fully pretrained on the large-scale manual recording dataset (source domain).
2. A **student model** of identical architecture is initialized with teacher weights and fine-tuned on labeled PAM samples (target domain).
3. During fine-tuning, the **cross-entropy loss** learns target-domain labels while **soft labels from the frozen teacher** provide a knowledge-distillation constraint.

This dual-objective optimization steers model parameters toward PAM statistics while preserving the discriminative structure learned on the source domain.

## Repository Layout

```
├── create_data.py                    # Generate train/test lists & label lists
├── extract_features.py               # Pre-extract .npy features (optional)
├── train.py                          # PAM fine-tuning with teacher–student self-distillation
├── eval.py                           # Standard evaluation (loss/acc/F1/recall)
├── infer.py                          # Single-audio inference
├── experiment_catastrophic_forgetting.py  # Catastrophic-forgetting analysis: fine-tune on PAM, evaluate on BOTH domains
├── plot_results.py                   # Bar-chart visualization of accuracy vs. PAM:source ratio
├── regenerate_plots.py               # Re-generate paper figures
├── visualize_tsne.py                 # t-SNE embedding visualization
├── configs/                          # YAML experiment configs
├── macls/                            # Shared core library (trainer/predictor/models/featurizers)
└── docs/images/                      # Screenshots / logs
```

> `dataset/`, `models/`, `output/` and `log/` are generated locally at runtime and are excluded from version control (see `.gitignore`).

## Installation

```bash
conda create -n voiceprint python=3.8 -y
conda activate voiceprint
pip install torch torchaudio numpy scipy librosa matplotlib scikit-learn pyyaml loguru visualdl
```

## Usage

### 1. Prepare data

Organize manual-recording audio into `dataset/audio/<class_name>/` and PAM audio into `dataset/PAM/`, then:

```bash
python create_data.py --audio_path dataset/audio --list_path dataset/fold
```

### 2. Train the teacher (source domain)

First fully pretrain the teacher on the manual recordings:

```bash
python train.py --configs configs/resnet_50_SE_ECA.yml --finetune_pam False
```

### 3. Fine-tune the student on PAM (target domain) with self-distillation

```bash
python train.py --configs configs/resnet_50_SE_ECA.yml \
    --finetune_pam True \
    --teacher_model_path models/resnet_50_SE_ECA/Mel/fold4/resnet_50_SE_ECA_MelSpectrogram/best_model/model.pth \
    --pam_data_root dataset/PAM \
    --pam_split_ratio 8:2 \
    --distill_temperature 4.0 \
    --distill_weight 1.0 \
    --freeze_mode head_only
```

Key options:

| Argument | Default | Description |
|---|---|---|
| `--finetune_pam` | `True` | Enable PAM two-class controlled fine-tuning |
| `--teacher_model_path` | – | Pretrained teacher model path |
| `--pam_data_root` | `dataset/PAM` | PAM data root |
| `--replay_ratio` | `0.5` | Fraction of source-domain samples replayed in each batch (≥0.5) |
| `--pam_split_ratio` | `8:2` | PAM train/test split ratio |
| `--distill_temperature` | `4.0` | Knowledge-distillation temperature |
| `--distill_weight` | `1.0` | Distillation loss weight |
| `--freeze_mode` | `head_only` | Freeze strategy: `head_only` or `last_layer` |
| `--pam_eval_mode` | `multiclass` | PAM evaluation: `multiclass` / `binary` / `both` |

### 4. Evaluate

```bash
python eval.py --configs configs/resnet_50_SE_ECA.yml --resume_model <model.pth>
```

### 5. Catastrophic-forgetting analysis

Fine-tune on PAM while tracking both target-domain (PAM) and source-domain (manual) accuracy:

```bash
python experiment_catastrophic_forgetting.py --pretrained_model <teacher.pth> --max_epoch 25
```

### 6. Reproduce paper figures

```bash
python plot_results.py     # accuracy vs. PAM:source ratio bar chart
python regenerate_plots.py # regenerate all paper figures
```

## Citation

If you use this code, please cite the accompanying paper (see the top-level repository README).

## License

Released for research and conservation purposes.
