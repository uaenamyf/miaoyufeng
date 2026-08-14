#!/usr/bin/env python3
"""
raw 版两幅 t-SNE SVG 图（只输出 SVG，无 PCA / 无 PNG）
======================================================
1. prototype_small_sample_tsne_seed42.svg — 小样本：ns-2 各 10 条 + zwy-5 各 10 条
   （20 生物）+ 800 噪声 + 2 原型中心
2. prototype_bio_vs_noise_tsne.svg        — 全量：1749 生物（873 ns-2 + 876 zwy-5）
   + 800 噪声 + 2 原型中心

数据来源（raw 音频）：
  - 生物：experiments/eos_pam_prototype/fold_{fi}/pam_bio_emb_raw.npz
    （features_eos/pam_raw/{ns-2,zwy-5}/*.npy 经 eos_pam 模型提取）
  - 噪声：experiments/eos_pam_prototype/fold_{fi}/pam_env_emb.npz
    （PAM_noise_main 原始 mp3，800 条）
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from sklearn.manifold import TSNE

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

DST_BASE = "experiments/eos_pam_prototype"
N_BIO_PER_IND = 10   # 每个个体抽多少条
N_NOISE = 800        # 噪声条数


def _individuals_from_paths(paths):
    """从 npz 保存的 paths 识别个体（与 embedding 顺序严格一致）"""
    inds = []
    for p in paths:
        if '/pam_raw/ns-2/' in p:
            inds.append('ns-2')
        elif '/pam_raw/zwy-5/' in p:
            inds.append('zwy-5')
        else:
            inds.append('unknown')
    return np.array(inds)


def load_data(fi):
    """加载 raw bio embedding + 个体标签 + 噪声 embedding"""
    dst_fold = os.path.join(DST_BASE, f"fold_{fi}")
    d = np.load(os.path.join(dst_fold, "pam_bio_emb_raw.npz"))
    bio_emb = d['emb']
    inds = _individuals_from_paths(d['paths'])
    env_d = np.load(os.path.join(dst_fold, "pam_env_emb.npz"))
    emb_noise = env_d['emb']
    return bio_emb, inds, emb_noise


def plot_bio_vs_noise(ax, bio_pts, noise_pts, c_bio_2d, c_noise_2d,
                      n_bio, n_noise):
    """画 bio vs noise 散点图 + 中心（无标题）"""
    ax.scatter(noise_pts[:, 0], noise_pts[:, 1], c='#2ca02c', marker='^',
               s=12, alpha=0.4, label=f'PAM env. sound (N={n_noise})')
    ax.scatter(bio_pts[:, 0], bio_pts[:, 1], c='#1f77b4', marker='o',
               s=30, alpha=0.9, edgecolors='black', linewidths=0.5,
               label=f'White-headed langur calls (N={n_bio})')
    ax.scatter(c_bio_2d[0], c_bio_2d[1], c='#1f77b4', marker='*',
               s=250, edgecolors='black', linewidths=1.2, zorder=10,
               label='White-headed langur call prototype')
    ax.scatter(c_noise_2d[0], c_noise_2d[1], c='#2ca02c', marker='*',
               s=250, edgecolors='black', linewidths=1.2, zorder=10,
               label='PAM env. sound prototype')

    ax.set_xlabel('t-SNE 1', fontsize=11)
    ax.set_ylabel('t-SNE 2', fontsize=11)
    all_pts = np.vstack([bio_pts, noise_pts, [c_bio_2d], [c_noise_2d]])
    lim = np.max(np.abs(all_pts)) * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal', adjustable='box')
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#1f77b4', marker='o', linestyle='None',
               markersize=8, label=f'White-headed langur calls (N={n_bio})'),
        Line2D([0], [0], color='#2ca02c', marker='^', linestyle='None',
               markersize=8, label=f'PAM env. sound (N={n_noise})'),
        Line2D([0], [0], color='#1f77b4', marker='*', linestyle='None',
               markersize=10, label='White-headed langur call prototype'),
        Line2D([0], [0], color='#2ca02c', marker='*', linestyle='None',
               markersize=10, label='PAM env. sound prototype'),
    ]
    ax.legend(handles=legend_elements, loc='best', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)


def tsne_fit(all_emb, perplexity):
    """统一的 t-SNE 配置"""
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity,
                max_iter=2500, early_exaggeration=12, init='pca',
                learning_rate='auto', n_iter_without_progress=300)
    return tsne.fit_transform(all_emb)


def small_sample(fi, seed=42):
    """图 1：小样本 t-SNE（20 生物 + 800 噪声 + 2 中心）"""
    print(f"  [图1] 小样本 t-SNE (seed={seed}) ...")
    bio_emb, inds, emb_noise = load_data(fi)

    rng = np.random.RandomState(seed)
    idx_ns2 = np.where(inds == 'ns-2')[0]
    idx_zwy5 = np.where(inds == 'zwy-5')[0]
    sel_ns2 = rng.choice(idx_ns2, N_BIO_PER_IND, replace=False)
    sel_zwy5 = rng.choice(idx_zwy5, N_BIO_PER_IND, replace=False)
    emb_bio = np.vstack([bio_emb[sel_ns2], bio_emb[sel_zwy5]])

    c_bio = emb_bio.mean(axis=0)
    c_noise = emb_noise.mean(axis=0)
    all_emb = np.vstack([emb_bio, emb_noise, c_bio, c_noise])
    r = tsne_fit(all_emb, perplexity=30)

    n_bio = len(emb_bio)
    n_noise = len(emb_noise)
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    plot_bio_vs_noise(ax, r[:n_bio], r[n_bio:n_bio + n_noise],
                      r[n_bio + n_noise], r[n_bio + n_noise + 1],
                      n_bio, n_noise)
    plt.tight_layout()
    out = os.path.join(DST_BASE, f'fold_{fi}',
                       f'prototype_small_sample_tsne_seed{seed}.svg')
    plt.savefig(out, format='svg', bbox_inches='tight')
    plt.close()
    print(f"    → {out}")


def full_bio_vs_noise(fi):
    """图 2：全量生物 vs 噪声 t-SNE（1749 生物 + 800 噪声 + 2 中心）"""
    print(f"  [图2] 全量 bio vs noise t-SNE ...")
    bio_emb, inds, emb_noise = load_data(fi)
    emb_ns2 = bio_emb[inds == 'ns-2']
    emb_zwy5 = bio_emb[inds == 'zwy-5']
    bio_all = np.vstack([emb_ns2, emb_zwy5])

    c_bio = bio_all.mean(axis=0)
    c_noise = emb_noise.mean(axis=0)
    all_emb = np.vstack([bio_all, emb_noise, c_bio, c_noise])
    r = tsne_fit(all_emb, perplexity=50)

    n_bio = len(bio_all)
    n_noise = len(emb_noise)
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    plot_bio_vs_noise(ax, r[:n_bio], r[n_bio:n_bio + n_noise],
                      r[n_bio + n_noise], r[n_bio + n_noise + 1],
                      n_bio, n_noise)
    plt.tight_layout()
    out = os.path.join(DST_BASE, f'fold_{fi}', 'prototype_bio_vs_noise_tsne.svg')
    plt.savefig(out, format='svg', bbox_inches='tight')
    plt.close()
    print(f"    → {out}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=0)
    args = parser.parse_args()
    fi = args.fold
    print(f"Fold {fi}: 重新生成两幅 t-SNE SVG（raw 音频）")
    small_sample(fi, seed=42)
    full_bio_vs_noise(fi)
    print("完成！")


if __name__ == "__main__":
    main()
