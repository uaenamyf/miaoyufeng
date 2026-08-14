#!/usr/bin/env python3
"""一次性提取所有 EOS 实验所需音频的 MelSpectrogram 特征为 .npy"""
import os, sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import uuid
import numpy as np
import torch
import yaml
from tqdm import tqdm

from macls.data_utils.featurizer import AudioFeaturizer

# ═══ 配置 ═══
AUDIO_ROOT = "dataset/audio"
PAM_ROOT = "dataset/PAM"
ESC50_AUDIO = "ESC-50-master/audio"
FEATURE_ROOT = "dataset/features_eos"
CONFIG = "configs/resnet_50_SE_ECA_12class.yml"
BATCH_SIZE = 32
DEVICE = "cpu"  # MelSpectrogram 在 CPU 上提取

KNOWN_CLASSES = ["ds-1","ds-2","ds-3","hs","ns","stgy","stgy-2","stgy-west","stgy-west-2","zwy-1","zwy-2","zwy-3"]
UNKNOWN_CLASSES = ["ns-2","zwy-5"]
PAM_DIRS = {"ns-2_denoised": "ns-2", "zwy-5_denoised": "zwy-5"}

def collect_all_audio():
    """收集所有需要的音频文件路径"""
    files = []

    # 已知类
    for cls in KNOWN_CLASSES:
        d = os.path.join(AUDIO_ROOT, cls)
        if os.path.isdir(d):
            for fname in os.listdir(d):
                if fname.endswith(('.wav','.WAV')):
                    files.append(os.path.join(d, fname))

    # 未知类 (hand)
    for cls in UNKNOWN_CLASSES:
        d = os.path.join(AUDIO_ROOT, cls)
        if os.path.isdir(d):
            for fname in os.listdir(d):
                if fname.endswith(('.wav','.WAV')):
                    files.append(os.path.join(d, fname))

    # PAM
    for dname in PAM_DIRS:
        d = os.path.join(PAM_ROOT, dname)
        if os.path.isdir(d):
            for fname in os.listdir(d):
                if fname.endswith(('.wav','.WAV')):
                    files.append(os.path.join(d, fname))

    # ESC-50
    esc50d = ESC50_AUDIO
    if os.path.isdir(esc50d):
        for fname in os.listdir(esc50d):
            if fname.endswith(('.wav','.WAV')):
                files.append(os.path.join(esc50d, fname))

    return sorted(set(files))

def main():
    # 加载配置获取 featurizer 参数
    with open(CONFIG, 'r') as f:
        cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
    from macls.utils.utils import dict_to_object
    configs = dict_to_object(cfg)

    af = AudioFeaturizer(
        feature_method=configs.preprocess_conf.feature_method,
        use_hf_model=configs.preprocess_conf.get("use_hf_model", False),
        method_args=configs.preprocess_conf.get("method_args", {}),
    )
    target_sr = configs.dataset_conf.get('dataset', {}).get('sample_rate', 16000)
    max_duration = configs.dataset_conf.get('eval_conf', {}).get('max_duration', 3)

    from yeaudio.audio import AudioSegment

    all_files = collect_all_audio()
    print(f"共 {len(all_files)} 个音频文件")

    for audio_path in tqdm(all_files, desc="提取特征"):
        # 输出路径: 保持相对结构，.wav → .npy
        rel = audio_path
        for prefix in [AUDIO_ROOT, PAM_ROOT, ESC50_AUDIO]:
            if rel.startswith(prefix):
                rel = os.path.relpath(rel, prefix)
                break
        npy_path = os.path.join(FEATURE_ROOT, rel).replace('.wav', '.npy').replace('.WAV', '.npy')
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        if os.path.exists(npy_path):
            continue  # 跳过已提取

        try:
            seg = AudioSegment.from_file(audio_path)
            if seg.sample_rate != target_sr:
                seg.resample(target_sr)
            if seg.duration > max_duration:
                seg.crop(duration=max_duration, mode='eval')
            samples = torch.tensor(seg.samples, dtype=torch.float32)
            feature = af(samples).squeeze(0).numpy()
            np.save(npy_path, feature)
        except Exception as e:
            print(f"\n[错误] {audio_path}: {e}")
            continue

    print(f"\n完成! 特征保存在 {FEATURE_ROOT}")

if __name__ == "__main__":
    main()
