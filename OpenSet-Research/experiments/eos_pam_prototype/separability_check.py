#!/usr/bin/env python3
"""
原始特征空间（192 维 embedding）类可分性验证
============================================
不经过 PCA / t-SNE 降维，直接在原始 192 维特征上计算
“类间距离 / 类内距离” 比值，并做 permutation test 显著性检验。

指标定义（均为生物 = 正类 A，噪声 = 负类 B）：
  1. ratio_cent  = ||μ_A - μ_B|| / 平均(到各自类中心的距离)
  2. ratio_pair  = 跨类样本对平均距离 / 类内样本对平均距离
  3. Fisher      = 类间散度 trace(Sb) / 类内散度 trace(Sw)
  4. cos_sim     = 类中心余弦相似度（越接近 0 越可分）
  5. p_cent / p_pair = permutation test p 值（打乱标签后真实比值 >= 随机比值的比例）

数据配置（与两张 t-SNE 图一致）：
  - 小样本: ns-2/zwy-5 各 10 条（seed 42）共 20 条生物 + 800 条噪声
  - 全量  : 全部 1571 条生物 + 800 条噪声
"""
import os, sys, json
import numpy as np
from scipy.spatial.distance import pdist, cdist

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from visualize_pca import load_full_data, load_small_sample

DST_BASE = "experiments/eos_pam_prototype"


def _dist_to_cent_ratio(A, B):
    """到类中心的平均距离 vs 中心间距离"""
    mu_a, mu_b = A.mean(0), B.mean(0)
    n_a, n_b = len(A), len(B)
    wa = np.linalg.norm(A - mu_a, axis=1).mean()
    wb = np.linalg.norm(B - mu_b, axis=1).mean()
    within = (n_a * wa + n_b * wb) / (n_a + n_b)
    between = np.linalg.norm(mu_a - mu_b)
    return between, within, between / within


def _pairwise_ratio(A, B):
    """类内样本对平均距离 vs 跨类样本对平均距离"""
    within = np.concatenate([pdist(A), pdist(B)]).mean()
    between = cdist(A, B).mean()
    return between, within, between / within


def _fisher(A, B):
    """Fisher 判别比：trace(Sb) / trace(Sw)"""
    mu_a, mu_b = A.mean(0), B.mean(0)
    mu = np.vstack([A, B]).mean(0)
    sb = len(A) * np.sum((mu_a - mu) ** 2) + len(B) * np.sum((mu_b - mu) ** 2)
    sw = np.sum((A - mu_a) ** 2) + np.sum((B - mu_b) ** 2)
    return sb / sw


def _cos_sim(A, B):
    """类中心余弦相似度"""
    mu_a, mu_b = A.mean(0), B.mean(0)
    return (mu_a @ mu_b) / (np.linalg.norm(mu_a) * np.linalg.norm(mu_b))


def permutation_test(A, B, n_perm=1000, seed=42, sample=300):
    """打乱标签，比较真实比值在随机分布中的位置"""
    X = np.vstack([A, B])
    n_a = len(A)
    n = n_a + len(B)
    n_b = len(B)
    rng = np.random.RandomState(seed)

    # 真实值
    _, _, obs_cent = _dist_to_cent_ratio(A, B)
    _, _, obs_pair = _pairwise_ratio(A, B)

    cnt_cent = 0
    perm_cent = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        Ap, Bp = X[p[:n_a]], X[p[n_a:]]
        _, _, r = _dist_to_cent_ratio(Ap, Bp)
        perm_cent.append(r)
        cnt_cent += (r >= obs_cent)

    # pairwise 版本：permutation 用抽样近似（均值是无偏的，规模一致才可比）
    n_a_s = min(n_a, sample)
    n_b_s = min(n_b, sample)
    cnt_pair = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        Ap, Bp = X[p[:n_a_s]], X[p[n_a_s:n_a_s + n_b_s]]
        r = _pairwise_ratio(Ap, Bp)[2]
        cnt_pair += (r >= obs_pair)

    p_cent = (cnt_cent + 1) / (n_perm + 1)
    p_pair = (cnt_pair + 1) / (n_perm + 1)
    p50, p95, p99 = np.percentile(perm_cent, [50, 95, 99])

    return {
        'obs_cent': float(obs_cent),
        'obs_pair': float(obs_pair),
        'p_cent': float(p_cent),
        'p_pair': float(p_pair),
        'null_p50': float(p50),
        'null_p95': float(p95),
        'null_p99': float(p99),
    }


def analyze(name, A, B, n_perm=1000):
    print(f"\n{'='*70}")
    print(f"配置: {name}   |  A(生物)={len(A)}, B(噪声)={len(B)}, 维度={A.shape[1]}")
    print(f"{'='*70}")

    bet_c, win_c, ratio_c = _dist_to_cent_ratio(A, B)
    bet_p, win_p, ratio_p = _pairwise_ratio(A, B)
    fisher = _fisher(A, B)
    cos = _cos_sim(A, B)
    perm = permutation_test(A, B, n_perm=n_perm)

    print("\n[距离] (欧氏距离)")
    print(f"  类中心间距离            : {bet_c:.4f}")
    print(f"  平均到类中心距离(类内)   : {win_c:.4f}")
    print(f"  ratio_cent (中心/类内)   : {ratio_c:.4f}   <- 关键指标")
    print(f"  跨类样本对平均距离(类间) : {bet_p:.4f}")
    print(f"  类内样本对平均距离(类内) : {win_p:.4f}")
    print(f"  ratio_pair (跨类/类内)   : {ratio_p:.4f}   <- 关键指标")
    print(f"\n[判别]")
    print(f"  Fisher 比 trace(Sb)/trace(Sw): {fisher:.4f}")
    print(f"  类中心余弦相似度          : {cos:.4f}  (0=正交可分, 1=同向)")
    print(f"\n[Permutation test, n_perm={n_perm}]")
    print(f"  真实 ratio_cent = {ratio_c:.4f}，随机打乱标签后中位数 {perm['null_p50']:.4f}, "
          f"95%分位 {perm['null_p95']:.4f}, 99%分位 {perm['null_p99']:.4f}")
    print(f"  p_cent = {perm['p_cent']:.4f}   p_pair = {perm['p_pair']:.4f}")

    verdict = "显著大于 1（可分性成立）" if (ratio_c > 1.5 and ratio_p > 1.5 and
                                           perm['p_cent'] < 0.01) else "需谨慎"
    print(f"\n  结论: {verdict}")

    return {
        'name': name,
        'n_bio': int(len(A)),
        'n_noise': int(len(B)),
        'dim': int(A.shape[1]),
        'between_cent_dist': float(bet_c),
        'within_cent_dist': float(win_c),
        'ratio_cent': float(ratio_c),
        'between_pair_dist': float(bet_p),
        'within_pair_dist': float(win_p),
        'ratio_pair': float(ratio_p),
        'fisher_trace': float(fisher),
        'center_cos_sim': float(cos),
        **perm,
        'verdict': verdict,
    }


def main():
    results = {}

    # 配置 1: 小样本（对应 prototype_small_sample_tsne_seed42.svg / _pca_）
    emb_bio, emb_noise = load_small_sample(0, seed=42)
    results['small_sample'] = analyze('小样本 (20 生物 + 800 噪声)', emb_bio, emb_noise)

    # 配置 2: 全量（对应 prototype_bio_vs_noise_tsne.svg / _pca_）
    emb_ns2, emb_zwy5, emb_noise_full = load_full_data(0)
    bio_all = np.vstack([emb_ns2, emb_zwy5])
    results['full'] = analyze('全量 (1571 生物 + 800 噪声)', bio_all, emb_noise_full)

    out_json = os.path.join(DST_BASE, 'fold_0', 'separability_metrics.json')
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {out_json}")


if __name__ == "__main__":
    main()
