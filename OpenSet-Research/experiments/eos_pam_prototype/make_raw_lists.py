#!/usr/bin/env python3
"""
生成 raw 版 unknown_pam 列表（用于原型可视化改用 raw 音频）
============================================================
- denoised 版: dataset/PAM/ns-2_denoised/*.wav (759) + zwy-5_denoised/*.wav (812)
- raw 版:      dataset/features_eos/pam_raw/ns-2/*.npy (873) + zwy-5/*.npy (876)

raw 版列表格式与 eos_include_unknown_raw 一致：
    dataset/features_eos/pam_raw/{ind}/xxx.npy\t12

输出：experiments/eos_pam_prototype/lists_raw/unknown_pam_raw.txt
"""
import os
import glob

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DST_DIR = os.path.join(_PROJECT_ROOT, "experiments", "eos_pam_prototype", "lists_raw")

INDIVIDUALS = ['ns-2', 'zwy-5']
LABEL = 12  # 与 denoised 版 unknown_pam.txt 保持一致


def main():
    os.makedirs(DST_DIR, exist_ok=True)
    out_path = os.path.join(DST_DIR, "unknown_pam_raw.txt")

    lines = []
    for ind in INDIVIDUALS:
        feat_dir = os.path.join(_PROJECT_ROOT, "dataset", "features_eos", "pam_raw", ind)
        npy_files = sorted(glob.glob(os.path.join(feat_dir, "*.npy")))
        print(f"  {ind}: {len(npy_files)} 个 .npy 特征")
        for f in npy_files:
            rel = os.path.relpath(f, _PROJECT_ROOT)
            lines.append(f"{rel}\t{LABEL}")

    with open(out_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"\n共 {len(lines)} 条，写入: {out_path}")


if __name__ == "__main__":
    main()
