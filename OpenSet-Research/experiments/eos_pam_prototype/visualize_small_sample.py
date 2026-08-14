#!/usr/bin/env python3
"""
小样本原型可视化（20条生物 + 800条噪声）
==========================================
从 unknown_pam 中各取 ns-2 和 zwy-5 各 10 条（共 20 条生物），
环境噪声保持 800 条不变，生成生物 vs 环境的 t-SNE 图。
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

SRC_BASE = "experiments/eos_pam/kfold_cv/pam"
DST_BASE = "experiments/eos_pam_prototype"
N_FOLDS = 5
N_BIO_PER_IND = 10   # 每个个体抽多少条
N_NOISE = 800        # 噪声保持 800 条

# ── 数据源切换 ──
# use_raw=True  → 使用 raw 音频 (features_eos/pam_raw, pam_bio_emb_raw.npz)
# use_raw=False → 使用 denoised 音频 (PAM/*_denoised, pam_bio_emb.npz)
USE_RAW = True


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


def load_and_sample(fi, seed=42):
    """加载 fold fi 的数据，按要求抽样"""
    src_fold = os.path.join(SRC_BASE, f"fold_{fi}")
    list_dir = os.path.join(src_fold, "lists")
    dst_fold = os.path.join(DST_BASE, f"fold_{fi}")

    if USE_RAW:
        # raw 版：直接从 npz 的 paths 识别个体（顺序严格一致）
        d = np.load(os.path.join(dst_fold, "pam_bio_emb_raw.npz"))
        bio_emb = d['emb']
        inds = _individuals_from_paths(d['paths'])
    else:
        # denoised 版：按列表文件顺序读个体
        individuals = []
        paths = []
        with open(os.path.join(list_dir, "unknown_pam.txt")) as f:
            for line in f:
                parts = line.strip().split('\t')
                path = parts[0]
                paths.append(path)
                for p in path.split('/'):
                    if p.endswith('_denoised'):
                        individuals.append(p.replace('_denoised', ''))
                        break
                else:
                    individuals.append('unknown')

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
    bio_labels = np.array(['ns-2']*N_BIO_PER_IND + ['zwy-5']*N_BIO_PER_IND)

    # 环境噪声（全部 800 条）
    env_d = np.load(os.path.join(dst_fold, "pam_env_emb.npz"))
    emb_noise = env_d['emb']

    print(f"  抽样: ns-2={N_BIO_PER_IND}, zwy-5={N_BIO_PER_IND}, noise={len(emb_noise)}")

    return emb_bio, bio_labels, emb_noise


def visualize_fold(fi, seed=42):
    print(f"Fold {fi}: 加载数据...")
    emb_bio, bio_labels, emb_noise = load_and_sample(fi, seed=seed)

    # 计算中心
    c_bio = emb_bio.mean(axis=0)
    c_noise = emb_noise.mean(axis=0)

    # 余弦相似度
    cos_sim = (c_bio @ c_noise) / (np.linalg.norm(c_bio) * np.linalg.norm(c_noise))
    print(f"  生物-噪声中心余弦相似度: {cos_sim:.4f}")

    # t-SNE（更多迭代 + PCA 初始化 + 更大的 early exaggeration，让簇更清晰）
    print("  t-SNE 降维...")
    all_emb = np.vstack([emb_bio, emb_noise, c_bio, c_noise])
    tsne = TSNE(n_components=2,
                random_state=42,
                perplexity=30,
                max_iter=2500,          # 增加迭代次数，保证收敛
                early_exaggeration=12,  # 早期放大，让簇更分开
                init='pca',             # PCA 初始化，更稳定、更好看
                learning_rate='auto',
                n_iter_without_progress=300)
    r = tsne.fit_transform(all_emb)
    print(f"  t-SNE 实际迭代次数: {tsne.n_iter_}")

    n_bio = len(emb_bio)
    n_noise = len(emb_noise)
    bio_pts = r[:n_bio]
    noise_pts = r[n_bio:n_bio + n_noise]
    c_bio_2d = r[n_bio + n_noise]
    c_noise_2d = r[n_bio + n_noise + 1]

    # 画图（正方形，等比例坐标轴）
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # 噪声
    ax.scatter(noise_pts[:, 0], noise_pts[:, 1], c='#2ca02c', marker='^',
               s=12, alpha=0.4, label=f'PAM env. sound (N={n_noise})')
    # 生物（ns-2 + zwy-5 统一为同色，代表白头叶猴叫声）
    ax.scatter(bio_pts[:, 0], bio_pts[:, 1], c='#1f77b4', marker='o',
               s=30, alpha=0.9, edgecolors='black', linewidths=0.5,
               label=f'White-headed langur calls (N={len(bio_pts)})')
    # 中心
    ax.scatter(c_bio_2d[0], c_bio_2d[1], c='#1f77b4', marker='*',
               s=250, edgecolors='black', linewidths=1.2, zorder=10,
               label='White-headed langur call prototype')
    ax.scatter(c_noise_2d[0], c_noise_2d[1], c='#2ca02c', marker='*',
               s=250, edgecolors='black', linewidths=1.2, zorder=10,
               label='PAM env. sound prototype')

    ax.set_xlabel('t-SNE 1', fontsize=11)
    ax.set_ylabel('t-SNE 2', fontsize=11)
    # 强制 x/y 轴范围完全一致，刻度相同
    all_pts = np.vstack([bio_pts, noise_pts, c_bio_2d, c_noise_2d])
    lim = np.max(np.abs(all_pts)) * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal', adjustable='box')
    # 自定义图例，控制每种 marker 的显示大小
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#1f77b4', marker='o', linestyle='None',
               markersize=8, label=f'White-headed langur calls (N={len(bio_pts)})'),
        Line2D([0], [0], color='#2ca02c', marker='^', linestyle='None',
               markersize=8, label=f'PAM env. sound (N={n_noise})'),
        Line2D([0], [0], color='#1f77b4', marker='*', linestyle='None',
               markersize=10, label='White-headed langur call prototype'),
        Line2D([0], [0], color='#2ca02c', marker='*', linestyle='None',
               markersize=10, label='PAM env. sound prototype'),
    ]
    ax.legend(handles=legend_elements, loc='best', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(DST_BASE, f'fold_{fi}', f'prototype_small_sample_tsne_seed{seed}.svg')
    plt.savefig(out_path, format='svg', bbox_inches='tight')
    plt.close()
    print(f"  保存到: {out_path}")

    # 顺便算一下 LOO 准确率（20 条生物 vs 800 条噪声）
    correct = 0
    for i in range(len(emb_bio)):
        # 留一法：去掉第 i 条，重新算生物中心
        mask = np.ones(len(emb_bio), dtype=bool)
        mask[i] = False
        c_bio_loo = emb_bio[mask].mean(axis=0)
        # 余弦相似度
        s_bio = (emb_bio[i] @ c_bio_loo) / (np.linalg.norm(emb_bio[i]) * np.linalg.norm(c_bio_loo))
        s_noise = (emb_bio[i] @ c_noise) / (np.linalg.norm(emb_bio[i]) * np.linalg.norm(c_noise))
        if s_bio > s_noise:
            correct += 1
    bio_acc = correct / len(emb_bio)

    correct_n = 0
    for i in range(len(emb_noise)):
        mask = np.ones(len(emb_noise), dtype=bool)
        mask[i] = False
        c_noise_loo = emb_noise[mask].mean(axis=0)
        s_bio = (emb_noise[i] @ c_bio) / (np.linalg.norm(emb_noise[i]) * np.linalg.norm(c_bio))
        s_noise = (emb_noise[i] @ c_noise_loo) / (np.linalg.norm(emb_noise[i]) * np.linalg.norm(c_noise_loo))
        if s_noise > s_bio:
            correct_n += 1
    noise_acc = correct_n / len(emb_noise)
    total_acc = (correct + correct_n) / (len(emb_bio) + len(emb_noise))
    print(f"  LOO 准确率: total={total_acc*100:.2f}%, bio={bio_acc*100:.2f}%, noise={noise_acc*100:.2f}%")

    return total_acc, bio_acc, noise_acc


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=None,
                        help='只跑指定 fold；默认跑全部 5 个')
    parser.add_argument('--seed', type=int, nargs='+', default=[42, 123, 456],
                        help='指定 seed 列表')
    args = parser.parse_args()

    os.makedirs(os.path.join(DST_BASE, 'images'), exist_ok=True)

    seeds = args.seed
    folds = [args.fold] if args.fold is not None else range(N_FOLDS)
    all_results = {}

    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"Seed {seed}")
        print(f"{'='*50}")
        total_list, bio_list, noise_list = [], [], []
        for fi in folds:
            t, b, n = visualize_fold(fi, seed=seed)
            total_list.append(t)
            bio_list.append(b)
            noise_list.append(n)

        print(f"\nSeed {seed} {len(folds)}-fold 汇总:")
        print(f"  Total acc: {np.mean(total_list)*100:.2f}% ± {np.std(total_list)*100:.2f}%")
        print(f"  Bio acc:   {np.mean(bio_list)*100:.2f}% ± {np.std(bio_list)*100:.2f}%")
        print(f"  Noise acc: {np.mean(noise_list)*100:.2f}% ± {np.std(noise_list)*100:.2f}%")

        all_results[f'seed_{seed}'] = {
            'total_mean': float(np.mean(total_list)),
            'total_std': float(np.std(total_list)),
            'bio_mean': float(np.mean(bio_list)),
            'bio_std': float(np.std(bio_list)),
            'noise_mean': float(np.mean(noise_list)),
            'noise_std': float(np.std(noise_list)),
        }

    # 保存汇总
    import json
    out_json = os.path.join(DST_BASE, 'small_sample_summary.json')
    with open(out_json, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n汇总结果保存到: {out_json}")


if __name__ == "__main__":
    main()
