#!/usr/bin/env python3
"""
only_12_known_raw — 数据准备
============================
场景: 12个原始个体为已知类 (labels 0-11), ns-2 和 zwy-5 都作为未知个体.
已知类只来自 dataset/audio/ 下的 12 个文件夹, 不包含 ns-2 和 zwy-5.

PAM 使用原始(不降噪)数据 (dataset/features_eos/pam_raw/).

未知测试集: ns-2(manual + rawPAM) + zwy-5(manual + rawPAM) 合并.
per-type 分类: manual = audio/ns-2 + audio/zwy-5, pam = PAM/ns-2 + PAM/zwy-5.

EOS 负样本: PAM_noise_main (label 12).
"""
import os, sys
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split
import json

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

# ═══════════════ CONFIG ═══════════════
SEED = 42
N_FOLDS = 5
VAL_FRAC = 0.2
NUM_KNOWN = 12        # 12 个原始个体, labels 0-11
EOS_UNKNOWN_LABEL = 12  # EOS 负样本和未知样本的 label

LABEL_12 = "dataset/openset_12class/label_list.txt"
AUDIO_ROOT = "dataset/audio"
PAM_ROOT = "dataset/PAM"
FEAT_ROOT = "dataset/features_eos"
PAM_RAW_FEAT = "dataset/features_eos/pam_raw"
PAM_NOISE_FEAT = "dataset/features_eos/pam_noise"

KNOWN_12 = ["ds-1","ds-2","ds-3","hs","ns","stgy","stgy-2","stgy-west","stgy-west-2","zwy-1","zwy-2","zwy-3"]

OUT_BASE = "experiments/only_12_known_raw"
# ═══════════════════════════════════════

_FEAT_MAP = {
    "dataset/audio": "dataset/features_eos",
}


def wav2npy(p):
    """Convert audio path to .npy feature path."""
    cwd = os.getcwd()
    for ar, fr in _FEAT_MAP.items():
        pf = os.path.join(cwd, ar)
        if p.startswith(pf):
            return os.path.join(fr, os.path.relpath(p, pf)).replace('.wav','.npy').replace('.WAV','.npy').replace('.mp3','.npy').replace('.MP3','.npy')
        if p.startswith(ar):
            return os.path.join(fr, os.path.relpath(p, ar)).replace('.wav','.npy').replace('.WAV','.npy').replace('.mp3','.npy').replace('.MP3','.npy')
    return p


def raw_pam_npy_path(audio_path):
    """Convert raw PAM audio path to .npy feature path under pam_raw/."""
    cwd = os.getcwd()
    prefix = os.path.join(cwd, "dataset/PAM")
    if audio_path.startswith(prefix):
        rel = os.path.relpath(audio_path, prefix)
    elif audio_path.startswith("dataset/PAM"):
        rel = os.path.relpath(audio_path, "dataset/PAM")
    else:
        return audio_path
    return os.path.join("dataset/features_eos/pam_raw", rel).replace('.mp3','.npy').replace('.MP3','.npy').replace('.wav','.npy').replace('.WAV','.npy')


def get_label_mapping():
    """Get original label mapping for the 12 known classes."""
    with open(LABEL_12) as f:
        n2i = {l.split('\t')[0]: int(l.split('\t')[1]) for l in f if '\t' in l}
    orig_labels = sorted(set(n2i.values()))
    orig_to_model = {orig: i for i, orig in enumerate(orig_labels)}
    return n2i, orig_to_model


def collect_known_items():
    """
    Collect all known class items — only the 12 original classes.
    Returns: list of (feat_path, model_label) where model_label ∈ [0, 11]
    NOTE: Does NOT include ns-2 or zwy-5.
    """
    n2i, orig_to_model = get_label_mapping()
    items = []

    for c in KNOWN_12:
        d = os.path.join(AUDIO_ROOT, c)
        if not os.path.isdir(d):
            continue
        orig_lid = n2i.get(c)
        if orig_lid is None:
            continue
        model_lid = orig_to_model[orig_lid]
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(('.wav', '.WAV')):
                continue
            np_ = wav2npy(os.path.join(d, fn))
            if os.path.isfile(np_):
                items.append((np_, model_lid))

    return items


def collect_unknown_items():
    """
    Collect unknown test items — ns-2 + zwy-5 (each with manual + raw PAM).
    Returns dict with keys: 'manual', 'pam', 'mix'
    per-type: manual = audio/ns-2 + audio/zwy-5, pam = PAM/ns-2 + PAM/zwy-5
    All items get label = -1 (unknown).
    """
    items = {}
    unknown_classes = ["ns-2", "zwy-5"]

    # Manual recordings: audio/ns-2 + audio/zwy-5
    manual_items = []
    for uc in unknown_classes:
        d = os.path.join(AUDIO_ROOT, uc)
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(('.wav', '.WAV')):
                    continue
                np_ = wav2npy(os.path.join(d, fn))
                if os.path.isfile(np_):
                    manual_items.append((np_, -1))
    items['manual'] = manual_items

    # Raw PAM recordings: PAM/ns-2 + PAM/zwy-5
    pam_items = []
    for uc in unknown_classes:
        pam_dir = os.path.join(PAM_ROOT, uc)
        if os.path.isdir(pam_dir):
            for fn in sorted(os.listdir(pam_dir)):
                if not fn.endswith(('.wav', '.WAV', '.mp3', '.MP3')):
                    continue
                np_ = raw_pam_npy_path(os.path.join(pam_dir, fn))
                if os.path.isfile(np_):
                    pam_items.append((np_, -1))
    items['pam'] = pam_items

    # Mix
    items['mix'] = manual_items + pam_items

    return items


def collect_pam_noise_items():
    """Collect PAM_noise .npy feature paths for EOS negatives (label = EOS_UNKNOWN_LABEL)."""
    feat_dir = Path(PAM_NOISE_FEAT)
    items = []
    if feat_dir.exists():
        for fn in sorted(feat_dir.glob("*.npy")):
            items.append((str(fn), EOS_UNKNOWN_LABEL))
    return items


def split_pam_noise_5fold(pam_noise_items):
    """Split PAM noise into 5 folds for EOS negatives."""
    np.random.seed(SEED)
    indices = np.random.permutation(len(pam_noise_items))
    n_per_fold = len(indices) // N_FOLDS
    fold_splits = {}
    for fi in range(N_FOLDS):
        test_start = fi * n_per_fold
        test_end = test_start + n_per_fold if fi < N_FOLDS - 1 else len(indices)
        test_idx = set(indices[test_start:test_end])
        train_items = [pam_noise_items[i] for i in indices if i not in test_idx]
        fold_splits[fi] = train_items
    return fold_splits


def write_list(path, items):
    """Write list file with feat_path\\tlabel."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for p, lb in items:
            f.write(f"{p}\t{lb}\n")


def prepare_scenario():
    """Prepare all lists for the only_12_known_raw scenario."""
    scenario_name = "only_12_known_raw"
    print(f"\n{'='*60}")
    print(f"  场景: {scenario_name}")
    print(f"  已知类: 12 个原始个体 (labels 0-11)")
    print(f"  未知类: ns-2 + zwy-5 (manual + rawPAM, 合并测试)")
    print(f"{'='*60}")

    out_dir = os.path.join(OUT_BASE)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Collect all items
    known_items = collect_known_items()
    unknown_items = collect_unknown_items()
    pam_noise_items = collect_pam_noise_items()
    pam_noise_splits = split_pam_noise_5fold(pam_noise_items)

    print(f"  已知类总数: {len(known_items)}")
    print(f"  未知 manual ({', '.join(['audio/ns-2', 'audio/zwy-5'])}): {len(unknown_items['manual'])}")
    print(f"  未知 rawPAM ({', '.join(['PAM/ns-2', 'PAM/zwy-5'])}): {len(unknown_items['pam'])}")
    print(f"  PAM_noise(总): {len(pam_noise_items)}")

    # 2. Stratified 5-fold split on known items (12 classes)
    X = np.array([p for p, _ in known_items])
    y = np.array([l for _, l in known_items])
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    fold_stats = []
    for fi, (tv_idx, te_idx) in enumerate(skf.split(X, y)):
        fold_dir = os.path.join(out_dir, f"fold_{fi}")
        lists_dir = os.path.join(fold_dir, "lists")
        os.makedirs(lists_dir, exist_ok=True)

        # Split train+val into train and val
        X_tv, y_tv = X[tv_idx], y[tv_idx]
        tri, vai = train_test_split(
            np.arange(len(X_tv)), test_size=VAL_FRAC,
            stratify=y_tv, random_state=SEED + fi
        )

        train_items = [(X_tv[i], int(y_tv[i])) for i in tri]
        val_items = [(X_tv[i], int(y_tv[i])) for i in vai]
        test_items = [(X[i], int(y[i])) for i in te_idx]

        # PAM_noise for this fold's EOS training
        this_fold_pam_noise = pam_noise_splits[fi]

        # Write lists
        write_list(os.path.join(lists_dir, "known_train.txt"), train_items)
        write_list(os.path.join(lists_dir, "known_val.txt"), val_items)
        write_list(os.path.join(lists_dir, "known_test.txt"), test_items)
        write_list(os.path.join(lists_dir, "pam_noise_negatives.txt"), this_fold_pam_noise)

        # Write OOD evaluation lists
        write_list(os.path.join(lists_dir, "unknown_manual.txt"), unknown_items['manual'])
        write_list(os.path.join(lists_dir, "unknown_pam.txt"), unknown_items['pam'])
        write_list(os.path.join(lists_dir, "unknown_mix.txt"), unknown_items['mix'])

        # Create realistic_mix list: PAM_noise_test + unknown_manual + unknown_pam
        pam_test_set = []
        pam_noise_paths = set(p[0] for p in this_fold_pam_noise)
        for p in pam_noise_items:
            if p[0] not in pam_noise_paths:
                pam_test_set.append(p)
        if len(pam_test_set) < 100:
            np.random.seed(SEED + fi + 100)
            perm = np.random.permutation(len(pam_noise_items))
            n_test = max(800, len(pam_noise_items) // 5)
            test_idx = set(perm[:n_test])
            pam_test_set = [pam_noise_items[i] for i in perm[:n_test]]

        realistic_mix = []
        for p, lb in pam_test_set:
            realistic_mix.append((p, lb, "pam_noise"))
        for p, lb in unknown_items['manual']:
            realistic_mix.append((p, lb, "unknown_manual"))
        for p, lb in unknown_items['pam']:
            realistic_mix.append((p, lb, "unknown_pam"))

        realistic_mix_path = os.path.join(lists_dir, "unknown_mix_realistic.txt")
        with open(realistic_mix_path, 'w') as f:
            for p, lb, typ in realistic_mix:
                f.write(f"{p}\t{lb}\t{typ}\n")

        realistic_mix_plain_path = os.path.join(lists_dir, "unknown_mix_realistic_plain.txt")
        with open(realistic_mix_plain_path, 'w') as f:
            for p, lb, _ in realistic_mix:
                f.write(f"{p}\t{lb}\n")

        stats = {
            "fold": fi,
            "train": len(train_items),
            "val": len(val_items),
            "test": len(test_items),
            "negatives": len(this_fold_pam_noise),
            "pam_noise_test": len(pam_test_set),
            "unknown_manual": len(unknown_items['manual']),
            "unknown_pam": len(unknown_items['pam']),
            "unknown_mix": len(unknown_items['mix']),
            "realistic_mix": len(realistic_mix),
        }
        fold_stats.append(stats)

        print(f"  Fold {fi}: train={len(train_items)} val={len(val_items)} "
              f"test={len(test_items)} neg={len(this_fold_pam_noise)} "
              f"realistic_mix={len(realistic_mix)}")

    # Summary
    print(f"\n  汇总 ({N_FOLDS} folds):")
    for k in ["train", "val", "test", "negatives", "pam_noise_test",
              "unknown_manual", "unknown_pam", "unknown_mix", "realistic_mix"]:
        vals = [s[k] for s in fold_stats]
        print(f"    {k}: {np.mean(vals):.0f} ± {np.std(vals):.0f}")

    # Save scenario config
    config = {
        "scenario": scenario_name,
        "num_known": NUM_KNOWN,
        "eos_unknown_label": EOS_UNKNOWN_LABEL,
        "known_classes": KNOWN_12,
        "unknown_classes": ["ns-2", "zwy-5"],
        "fold_stats": fold_stats,
    }
    with open(os.path.join(out_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=2)

    print(f"  ✅ {scenario_name} 准备完成")
    return fold_stats


def main():
    print("=" * 60)
    print("  only_12_known_raw: 数据准备")
    print("  (12个原始个体为已知, ns-2+zwy-5为未知, 使用原始不降噪PAM)")
    print("=" * 60)

    prepare_scenario()

    print("\n" + "=" * 60)
    print("  ✅ 准备完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()