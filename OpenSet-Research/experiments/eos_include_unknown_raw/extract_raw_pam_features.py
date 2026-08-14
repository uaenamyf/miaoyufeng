#!/usr/bin/env python3
"""
提取原始PAM数据(不降噪)的特征
从 dataset/PAM/ns-2 和 dataset/PAM/zwy-5 的 mp3 提取特征
"""
import os, sys, warnings
warnings.filterwarnings("ignore")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import yaml
import torch
import librosa
from tqdm import tqdm
from pathlib import Path

from macls.data_utils.featurizer import AudioFeaturizer
from macls.utils.utils import dict_to_object

# Config
CFG_PATH = "configs/resnet_50_SE_ECA_12class.yml"
TARGET_SR = 16000

RAW_PAM_DIRS = {
    "dataset/PAM/ns-2": "dataset/features_eos/pam_raw/ns-2",
    "dataset/PAM/zwy-5": "dataset/features_eos/pam_raw/zwy-5",
}


def load_audio(path):
    samples, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    return samples


def init_featurizer():
    with open(CFG_PATH) as f:
        cf = dict_to_object(yaml.load(f.read(), Loader=yaml.FullLoader))
    af = AudioFeaturizer(
        feature_method=cf.preprocess_conf.feature_method,
        use_hf_model=cf.preprocess_conf.get("use_hf_model", False),
        method_args=cf.preprocess_conf.get("method_args", {}),
    )
    return af, cf


def extract_dir(af, src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    audio_files = []
    for ext in ["*.wav", "*.WAV", "*.mp3", "*.MP3", "*.flac", "*.FLAC"]:
        audio_files.extend(sorted(Path(src_dir).glob(ext)))

    existing = set(os.listdir(dst_dir))
    to_process = [f for f in audio_files if f.stem + ".npy" not in existing]
    print(f"  {src_dir}: {len(audio_files)} total, {len(to_process)} to extract")

    if not to_process:
        return 0

    success = 0
    for audio_path in tqdm(to_process, desc=f"  {Path(src_dir).name}"):
        feat_path = os.path.join(dst_dir, audio_path.stem + ".npy")
        try:
            waveform = load_audio(str(audio_path))
            feat_tensor = af(torch.from_numpy(waveform).unsqueeze(0))
            np.save(feat_path, feat_tensor.squeeze(0).numpy())
            success += 1
        except Exception as e:
            print(f"\n  ❌ {audio_path.name}: {e}")
    return success


def main():
    print("=" * 60)
    print("  提取原始PAM特征 (不降噪)")
    print("=" * 60)

    af, cf = init_featurizer()
    print(f"  特征维度: {af.feature_dim}")

    total = 0
    for src, dst in RAW_PAM_DIRS.items():
        n = extract_dir(af, src, dst)
        total += n
        dst_count = len(os.listdir(dst))
        print(f"    → {dst}: {dst_count} features")

    print(f"\n  ✅ 完成! 本次提取: {total}")
    print(f"  所有特征已保存到 dataset/features_eos/pam_raw/")


if __name__ == '__main__':
    main()