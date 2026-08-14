#!/usr/bin/env python3
"""
为已有的两张 t-SNE 图生成对应的 PCA 图
========================================
1. prototype_small_sample_tsne_seed42.svg  -> prototype_small_sample_pca_seed42.svg
   (各 10 条生物 = 20 条 + 800 条噪声 + 2 原型中心)
2. prototype_bio_vs_noise_tsne.svg          -> prototype_bio_vs_noise_pca.svg
   (全部生物 + 全部噪声 + 2 原型中心)

数据加载逻辑与 visualize_small_sample.py / visualize_prototypes.py 完全一致，
仅把降维方法由 t-SNE 换成 PCA。
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from sklearn.decomposition import PCA

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

SRC_BASE = "experiments/eos_pam/kfold_cv/pam"
DST_BASE = "experiments/eos_pam_prototype"

# 小样本参数（与 visualize_small_sample.py 保持一致）
N_BIO_PER_IND = 10   # 每个个体抽多少条
N_NOISE = 800        # 噪声条数

# ── 数据源切换 ──
# use_raw=True  → 使用 raw 音频 (features_eos/pam_raw, pam_bio_emb_raw.npz)
# use_raw=False → 使用 denoised 音频 (PAM/*_denoised, pam_bio_emb.npz)
USE_RAW = True


def _read_individuals(list_dir):
    """读取 unknown_pam.txt 的个体标签（两个脚本共用逻辑）"""
    individuals = []
    with open(os.path.join(list_dir, "unknown_pam.txt")) as f:
        for line in f:
            path = line.strip().split('\t')[0]
            for p in path.split('/'):
                if p.endswith('_denoised'):
                    individuals.append(p.replace('_denoised', ''))
                    break
            else:
                individuals.append('unknown')
    return individuals


def _individuals_from_paths(paths):
    """从 npz 保存的 paths 识别个体（raw 版，与 embedding 顺序严格一致）"""
    inds = []
    for p in paths:
        if '/pam_raw/ns-2/' in p:
            inds.append('ns-2')
        elif '/pam_raw/zwy-5/' in p:
            inds.append('zwy-5')
        else:
            inds.append('unknown')
    return np.array(inds)


def load_full_data(fi):
    """全部生物 + 全部噪声（与 visualize_prototypes.py 的 load_data 一致）"""
    src_fold = os.path.join(SRC_BASE, f"fold_{fi}")
    list_dir = os.path.join(src_fold, "lists")
    dst_fold = os.path.join(DST_BASE, f"fold_{fi}")

    if USE_RAW:
        d = np.load(os.path.join(dst_fold, "pam_bio_emb_raw.npz"))
        bio_emb = d['emb']
        inds = _individuals_from_paths(d['paths'])
    else:
        individuals = _read_individuals(list_dir)
        bio_d = np.load(os.path.join(dst_fold, "pam_bio_emb.npz"))
        bio_emb = bio_d['emb']
        inds = np.array(individuals)

    emb_ns2 = bio_emb[inds == 'ns-2']
    emb_zwy5 = bio_emb[inds == 'zwy-5']

    env_d = np.load(os.path.join(dst_fold, "pam_env_emb.npz"))
    emb_noise = env_d['emb']

    return emb_ns2, emb_zwy5, emb_noise


def load_small_sample(fi, seed=42):
    """小样本抽样（与 visualize_small_sample.py 的 load_and_sample 一致）"""
    src_fold = os.path.join(SRC_BASE, f"fold_{fi}")
    list_dir = os.path.join(src_fold, "lists")
    dst_fold = os.path.join(DST_BASE, f"fold_{fi}")

    if USE_RAW:
        d = np.load(os.path.join(dst_fold, "pam_bio_emb_raw.npz"))
        bio_emb = d['emb']
        inds = _individuals_from_paths(d['paths'])
    else:
        individuals = _read_individuals(list_dir)
        bio_d = np.load(os.path.join(dst_fold, "pam_bio_emb.npz"))
        bio_emb = bio_d['emb']
        inds = np.array(individuals)

    # 各抽 N_BIO_PER_IND 条
    rng = np.random.RandomState(seed)
    idx_ns2 = np.where(inds == 'ns-2')[0]
    idx_zwy5 = np.where(inds == 'zwy-5')[0]
    sel_ns2 = rng.choice(idx_ns2, N_BIO_PER_IND, replace=False)
    sel_zwy5 = rng.choice(idx_zwy5, N_BIO_PER_IND, replace=False)

    emb_bio = np.vstack([bio_emb[sel_ns2], bio_emb[sel_zwy5]])

    env_d = np.load(os.path.join(dst_fold, "pam_env_emb.npz"))
    emb_noise = env_d['emb']

    return emb_bio, emb_noise


def plot_bio_vs_noise_pca(ax, bio_pts, noise_pts, c_bio_2d, c_noise_2d,
                          n_bio, n_noise, title, var_text):
    """画 bio vs noise 的 2D 散点图（风格与 t-SNE 图一致）"""
    # 噪声
    ax.scatter(noise_pts[:, 0], noise_pts[:, 1], c='#2ca02c', marker='^',
               s=12, alpha=0.4, label=f'PAM env. sound (N={n_noise})')
    # 生物（白头叶猴叫声）
    ax.scatter(bio_pts[:, 0], bio_pts[:, 1], c='#1f77b4', marker='o',
               s=30, alpha=0.9, edgecolors='black', linewidths=0.5,
               label=f'White-headed langur calls (N={n_bio})')
    # 中心
    ax.scatter(c_bio_2d[0], c_bio_2d[1], c='#1f77b4', marker='*',
               s=250, edgecolors='black', linewidths=1.2, zorder=10,
               label='White-headed langur call prototype')
    ax.scatter(c_noise_2d[0], c_noise_2d[1], c='#2ca02c', marker='*',
               s=250, edgecolors='black', linewidths=1.2, zorder=10,
               label='PAM env. sound prototype')

    ax.set_title(f'{title}\n{var_text}', fontsize=13, fontweight='bold')
    ax.set_xlabel('PCA 1', fontsize=11)
    ax.set_ylabel('PCA 2', fontsize=11)
    # 强制 x/y 轴范围完全一致，刻度相同
    all_pts = np.vstack([bio_pts, noise_pts, c_bio_2d, c_noise_2d])
    lim = np.max(np.abs(all_pts)) * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal', adjustable='box')
    # 自定义图例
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


def visualize_fold(fi, seed=42):
    print(f"Fold {fi}: 加载数据...")

    # ── 图 1：小样本 PCA（对应 prototype_small_sample_tsne_seed42.svg）──
    print("  小样本 PCA ...")
    emb_bio, emb_noise = load_small_sample(fi, seed=seed)
    c_bio = emb_bio.mean(axis=0)
    c_noise = emb_noise.mean(axis=0)
    all_emb = np.vstack([emb_bio, emb_noise, c_bio, c_noise])

    pca = PCA(n_components=2, random_state=42)
    r = pca.fit_transform(all_emb)

    n_bio = len(emb_bio)
    n_noise = len(emb_noise)
    bio_pts = r[:n_bio]
    noise_pts = r[n_bio:n_bio + n_noise]
    c_bio_2d = r[n_bio + n_noise]
    c_noise_2d = r[n_bio + n_noise + 1]
    var_text = (f'Explained variance: '
                f'{pca.explained_variance_ratio_[0]*100:.1f}% + '
                f'{pca.explained_variance_ratio_[1]*100:.1f}% '
                f'= {pca.explained_variance_ratio_.sum()*100:.1f}%')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    plot_bio_vs_noise_pca(ax, bio_pts, noise_pts, c_bio_2d, c_noise_2d,
                          n_bio, n_noise,
                          'PCA: Langur calls vs. PAM environmental sound',
                          var_text)
    plt.tight_layout()
    out1 = os.path.join(DST_BASE, f'fold_{fi}', f'prototype_small_sample_pca_seed{seed}.svg')
    plt.savefig(out1, format='svg', bbox_inches='tight')
    plt.savefig(out1.replace('.svg', '.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存到: {out1}")

    # ── 图 2：全量生物 vs 噪声 PCA（对应 prototype_bio_vs_noise_tsne.svg）──
    print("  全量 bio vs noise PCA ...")
    emb_ns2, emb_zwy5, emb_noise_full = load_full_data(fi)
    bio_all = np.vstack([emb_ns2, emb_zwy5])
    c_bio2 = bio_all.mean(axis=0)
    c_noise2 = emb_noise_full.mean(axis=0)
    all_emb2 = np.vstack([bio_all, emb_noise_full, c_bio2, c_noise2])

    pca2 = PCA(n_components=2, random_state=42)
    r2 = pca2.fit_transform(all_emb2)

    n_bio2 = len(bio_all)
    n_noise2 = len(emb_noise_full)
    bio_pts2 = r2[:n_bio2]
    noise_pts2 = r2[n_bio2:n_bio2 + n_noise2]
    c_bio_2d2 = r2[n_bio2 + n_noise2]
    c_noise_2d2 = r2[n_bio2 + n_noise2 + 1]
    var_text2 = (f'Explained variance: '
                 f'{pca2.explained_variance_ratio_[0]*100:.1f}% + '
                 f'{pca2.explained_variance_ratio_[1]*100:.1f}% '
                 f'= {pca2.explained_variance_ratio_.sum()*100:.1f}%')

    fig2, ax2 = plt.subplots(1, 1, figsize=(8, 8))
    plot_bio_vs_noise_pca(ax2, bio_pts2, noise_pts2, c_bio_2d2, c_noise_2d2,
                          n_bio2, n_noise2,
                          'PCA: Langur calls vs. PAM environmental sound',
                          var_text2)
    plt.tight_layout()
    out2 = os.path.join(DST_BASE, f'fold_{fi}', 'prototype_bio_vs_noise_pca.svg')
    plt.savefig(out2, format='svg', bbox_inches='tight')
    plt.savefig(out2.replace('.svg', '.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存到: {out2}")


def main():
    # 用户只需要 fold_0 对应的两张图
    visualize_fold(0, seed=42)
    print("\n完成！")


if __name__ == "__main__":
    main()
