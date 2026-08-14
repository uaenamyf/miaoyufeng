#!/usr/bin/env python3
"""
三中心原型可视化
=================
用 PCA 和 t-SNE 将 192 维 embedding 降到 2D，展示：
  - ns-2 个体（蓝）
  - zwy-5 个体（红）
  - 环境噪声（绿）
  - 三个原型中心（大星号）
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# 中文字体设置
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'AR PL UMing CN', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

SRC_BASE = "experiments/eos_pam/kfold_cv/pam"
DST_BASE = "experiments/eos_pam_prototype"
N_FOLDS = 5

# ── 数据源切换 ──
# use_raw=True  → 使用 raw 音频 (features_eos/pam_raw, pam_bio_emb_raw.npz)
# use_raw=False → 使用 denoised 音频 (PAM/*_denoised, pam_bio_emb.npz)
USE_RAW = True

# 配色
COLORS = {
    'ns-2': '#1f77b4',    # 蓝
    'zwy-5': '#d62728',   # 红
    'noise': '#2ca02c',   # 绿
}
MARKERS = {'ns-2': 'o', 'zwy-5': 's', 'noise': '^'}
LABELS_EN = {'ns-2': 'ns-2 (ind. 1)', 'zwy-5': 'zwy-5 (ind. 2)', 'noise': 'Env. noise'}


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


def load_data(fi):
    """加载 fold fi 的三组 embedding"""
    src_fold = os.path.join(SRC_BASE, f"fold_{fi}")
    list_dir = os.path.join(src_fold, "lists")
    dst_fold = os.path.join(DST_BASE, f"fold_{fi}")

    if USE_RAW:
        # raw 版：直接从 npz 的 paths 识别个体（顺序严格一致）
        d = np.load(os.path.join(dst_fold, "pam_bio_emb_raw.npz"))
        bio_emb = d['emb']
        inds = _individuals_from_paths(d['paths'])
    else:
        # denoised 版：按列表文件顺序读个体（与 extraction 时的 eval 排序保持一致）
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
        bio_d = np.load(os.path.join(dst_fold, "pam_bio_emb.npz"))
        bio_emb = bio_d['emb']
        inds = np.array(individuals)

    emb_ns2 = bio_emb[inds == 'ns-2']
    emb_zwy5 = bio_emb[inds == 'zwy-5']

    # 环境集
    env_d = np.load(os.path.join(dst_fold, "pam_env_emb.npz"))
    emb_noise = env_d['emb']

    return emb_ns2, emb_zwy5, emb_noise


def plot_2d(ax, emb_2d_dict, centers_2d_dict, title, method_name):
    """画 2D 散点图 + 中心"""
    for name in ['noise', 'ns-2', 'zwy-5']:
        pts = emb_2d_dict[name]
        # 抽样避免点太多
        if len(pts) > 500:
            idx = np.random.choice(len(pts), 500, replace=False)
            pts = pts[idx]
        ax.scatter(pts[:, 0], pts[:, 1], c=COLORS[name], marker=MARKERS[name],
                   s=15, alpha=0.5, label=LABELS_EN[name])

    # 画中心
    for name in ['noise', 'ns-2', 'zwy-5']:
        c = centers_2d_dict[name]
        ax.scatter(c[0], c[1], c=COLORS[name], marker='*',
                   s=400, edgecolors='black', linewidths=1.5, zorder=10,
                   label=f'{LABELS_EN[name]} center')

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(f'{method_name} 1', fontsize=11)
    ax.set_ylabel(f'{method_name} 2', fontsize=11)
    ax.legend(loc='best', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)


def visualize_fold(fi):
    print(f"Fold {fi}: 加载数据...")
    emb_ns2, emb_zwy5, emb_noise = load_data(fi)

    # 合并所有数据
    all_emb = np.vstack([emb_ns2, emb_zwy5, emb_noise])
    all_labels = np.array(['ns-2']*len(emb_ns2) + ['zwy-5']*len(emb_zwy5) + ['noise']*len(emb_noise))

    # 计算中心
    centers = {
        'ns-2': emb_ns2.mean(axis=0),
        'zwy-5': emb_zwy5.mean(axis=0),
        'noise': emb_noise.mean(axis=0),
    }

    # 把中心也加进去一起降维，保证一致性
    center_emb = np.array([centers['ns-2'], centers['zwy-5'], centers['noise']])
    combined = np.vstack([all_emb, center_emb])

    print(f"  总样本数: {len(all_emb)}, embedding 维度: {all_emb.shape[1]}")

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # ── PCA ──
    print("  PCA 降维...")
    pca = PCA(n_components=2, random_state=42)
    pca_result = pca.fit_transform(combined)

    n_data = len(all_emb)
    pca_data = pca_result[:n_data]
    pca_cent = pca_result[n_data:]
    pca_emb = {
        'ns-2': pca_data[all_labels == 'ns-2'],
        'zwy-5': pca_data[all_labels == 'zwy-5'],
        'noise': pca_data[all_labels == 'noise'],
    }
    pca_centers = {
        'ns-2': pca_cent[0],
        'zwy-5': pca_cent[1],
        'noise': pca_cent[2],
    }

    plot_2d(axes[0], pca_emb, pca_centers,
            f'PCA Visualization (Fold {fi})\nExplained variance: {pca.explained_variance_ratio_.sum()*100:.1f}%',
            'PCA')

    # ── t-SNE ──
    print("  t-SNE 降维...")
    # t-SNE 比较慢，抽样
    np.random.seed(42)
    n_per_class = 400
    idx_ns2 = np.random.choice(len(emb_ns2), min(n_per_class, len(emb_ns2)), replace=False)
    idx_zwy5 = np.random.choice(len(emb_zwy5), min(n_per_class, len(emb_zwy5)), replace=False)
    idx_noise = np.random.choice(len(emb_noise), min(n_per_class, len(emb_noise)), replace=False)

    tsne_emb_raw = np.vstack([emb_ns2[idx_ns2], emb_zwy5[idx_zwy5], emb_noise[idx_noise], center_emb])
    tsne_labels = np.array(['ns-2']*len(idx_ns2) + ['zwy-5']*len(idx_zwy5) + ['noise']*len(idx_noise))

    tsne = TSNE(n_components=2, random_state=42, perplexity=50, max_iter=1000)
    tsne_result = tsne.fit_transform(tsne_emb_raw)

    n_tsne_data = len(tsne_labels)
    tsne_data = tsne_result[:n_tsne_data]
    tsne_cent = tsne_result[n_tsne_data:]
    tsne_emb = {
        'ns-2': tsne_data[tsne_labels == 'ns-2'],
        'zwy-5': tsne_data[tsne_labels == 'zwy-5'],
        'noise': tsne_data[tsne_labels == 'noise'],
    }
    tsne_centers = {
        'ns-2': tsne_cent[0],
        'zwy-5': tsne_cent[1],
        'noise': tsne_cent[2],
    }

    plot_2d(axes[1], tsne_emb, tsne_centers,
            f't-SNE Visualization (Fold {fi})\nSampled {n_per_class} per class',
            't-SNE')

    plt.tight_layout()
    out_path = os.path.join(DST_BASE, f'fold_{fi}', 'prototype_visualization.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存到: {out_path}")

    # 额外：画一个只含两个生物个体的 t-SNE 图，看它们能不能分开
    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 8))
    bio_only = {
        'ns-2': tsne_emb['ns-2'],
        'zwy-5': tsne_emb['zwy-5'],
    }
    bio_centers = {
        'ns-2': tsne_centers['ns-2'],
        'zwy-5': tsne_centers['zwy-5'],
    }
    for name in ['ns-2', 'zwy-5']:
        pts = bio_only[name]
        ax2.scatter(pts[:, 0], pts[:, 1], c=COLORS[name], marker=MARKERS[name],
                    s=20, alpha=0.6, label=LABELS_EN[name])
        c = bio_centers[name]
        ax2.scatter(c[0], c[1], c=COLORS[name], marker='*',
                    s=500, edgecolors='black', linewidths=2, zorder=10,
                    label=f'{LABELS_EN[name]} center')
    ax2.set_title(f't-SNE: Two Langur Individuals (Fold {fi})', fontsize=14, fontweight='bold')
    ax2.set_xlabel('t-SNE 1', fontsize=11)
    ax2.set_ylabel('t-SNE 2', fontsize=11)
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path2 = os.path.join(DST_BASE, f'fold_{fi}', 'prototype_bio_only_tsne.png')
    plt.savefig(out_path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  生物个体图: {out_path2}")

    # 额外：生物整体 vs 环境噪声 两类 t-SNE 图
    fig3, ax3 = plt.subplots(1, 1, figsize=(8, 8))
    bio_all = np.vstack([emb_ns2, emb_zwy5])
    c_bio = bio_all.mean(axis=0)

    # 重新做一次 2 类 t-SNE（bio vs noise），使用全部数据
    np.random.seed(42)
    tsne2_emb = np.vstack([bio_all, emb_noise, [c_bio], [emb_noise.mean(axis=0)]])
    n_bio_all = len(bio_all)
    n_noise_all = len(emb_noise)
    tsne2 = TSNE(n_components=2, random_state=42, perplexity=50,
                 max_iter=2500, early_exaggeration=12, init='pca',
                 learning_rate='auto', n_iter_without_progress=300)
    r2 = tsne2.fit_transform(tsne2_emb)

    bio_pts = r2[:n_bio_all]
    noise_pts = r2[n_bio_all:n_bio_all + n_noise_all]
    c_bio_2d = r2[n_bio_all + n_noise_all]
    c_noise_2d = r2[n_bio_all + n_noise_all + 1]

    ax3.scatter(bio_pts[:, 0], bio_pts[:, 1], c='#1f77b4', marker='o',
                s=15, alpha=0.6, edgecolors='black', linewidths=0.3,
                label=f'Langur calls (N={len(bio_all)})')
    ax3.scatter(noise_pts[:, 0], noise_pts[:, 1], c='#2ca02c', marker='^',
                s=10, alpha=0.35, label=f'PAM env. sound (N={len(emb_noise)})')
    ax3.scatter(c_bio_2d[0], c_bio_2d[1], c='#1f77b4', marker='*',
                s=250, edgecolors='black', linewidths=1.2, zorder=10,
                label='White-headed langur call prototype')
    ax3.scatter(c_noise_2d[0], c_noise_2d[1], c='#2ca02c', marker='*',
                s=250, edgecolors='black', linewidths=1.2, zorder=10,
                label='PAM env. sound prototype')
    ax3.set_xlabel('t-SNE 1', fontsize=11)
    ax3.set_ylabel('t-SNE 2', fontsize=11)
    # 强制 x/y 轴范围完全一致
    all_pts3 = np.vstack([bio_pts, noise_pts, [c_bio_2d], [c_noise_2d]])
    lim3 = np.max(np.abs(all_pts3)) * 1.05
    ax3.set_xlim(-lim3, lim3)
    ax3.set_ylim(-lim3, lim3)
    ax3.set_aspect('equal', adjustable='box')
    from matplotlib.lines import Line2D
    legend_elements3 = [
        Line2D([0], [0], color='#1f77b4', marker='o', linestyle='None',
               markersize=8, label=f'Langur calls (N={len(bio_all)})'),
        Line2D([0], [0], color='#2ca02c', marker='^', linestyle='None',
               markersize=8, label=f'PAM env. sound (N={len(emb_noise)})'),
        Line2D([0], [0], color='#1f77b4', marker='*', linestyle='None',
               markersize=10, label='White-headed langur call prototype'),
        Line2D([0], [0], color='#2ca02c', marker='*', linestyle='None',
               markersize=10, label='PAM env. sound prototype'),
    ]
    ax3.legend(handles=legend_elements3, loc='best', fontsize=9, framealpha=0.9)
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path3 = os.path.join(DST_BASE, f'fold_{fi}', 'prototype_bio_vs_noise_tsne.svg')
    plt.savefig(out_path3, format='svg', bbox_inches='tight')
    plt.close()
    print(f"  生物vs噪声图: {out_path3}")


def main():
    os.makedirs(os.path.join(DST_BASE, 'images'), exist_ok=True)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=0)
    args = parser.parse_args()
    if args.fold is None:
        folds = range(N_FOLDS)
    else:
        folds = [args.fold]
    for fi in folds:
        visualize_fold(fi)
    print(f"\n全部完成！图片在 {DST_BASE}/fold_*/ 下")


if __name__ == "__main__":
    main()
