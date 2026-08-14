#!/usr/bin/env python3
"""
类可分性增强验证
================
在 separability_check.py 基础上补充：
  1. 多 seed 小样本稳定性（确认 20 条生物的高比值不是抽样运气）
  2. 三种预处理：raw / L2 归一化(=余弦距离) / z-score
  3. LDA 投影方向上的类间/类内比（最佳线性判别方向）
  4. 原型 + 余弦相似度 二分类准确率（能否区分开的直接证据）
"""
import os, sys, json
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from visualize_pca import load_full_data, load_small_sample

DST_BASE = "experiments/eos_pam_prototype"
EPS = 1e-8


def l2norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + EPS)


def zscore_all(A, B):
    """用全体数据(生物+噪声)统计标准化"""
    X = np.vstack([A, B])
    mu, sd = X.mean(0), X.std(0) + EPS
    return (A - mu) / sd, (B - mu) / sd


def ratio_cent(A, B):
    """中心间距离 / 平均到类中心距离"""
    mu_a, mu_b = A.mean(0), B.mean(0)
    n_a, n_b = len(A), len(B)
    wa = np.linalg.norm(A - mu_a, axis=1).mean()
    wb = np.linalg.norm(B - mu_b, axis=1).mean()
    within = (n_a * wa + n_b * wb) / (n_a + n_b)
    between = np.linalg.norm(mu_a - mu_b)
    return between, within, between / within


def ratio_lda(A, B, lam=1e-3):
    """LDA 投影方向上的类间/类内比（二分类）"""
    mu_a, mu_b = A.mean(0), B.mean(0)
    n_a, n_b = len(A), len(B)
    sw = np.cov(A.T) * (n_a - 1) + np.cov(B.T) * (n_b - 1)  # 类内散度
    d = sw.shape[0]
    reg = lam * np.trace(sw) / d
    w = np.linalg.solve(sw + reg * np.eye(d), mu_a - mu_b)
    proj_a = A @ w
    proj_b = B @ w
    wa = np.abs(proj_a - proj_a.mean()).mean()
    wb = np.abs(proj_b - proj_b.mean()).mean()
    within = (n_a * wa + n_b * wb) / (n_a + n_b)
    between = np.abs(proj_a.mean() - proj_b.mean())
    return between, within, between / within


def analyze(name, A, B, note=""):
    out = {'name': name, 'n_bio': int(len(A)), 'n_noise': int(len(B))}
    print(f"\n--- {name}  ({len(A)} bio / {len(B)} noise)  {note} ---")

    # raw
    b, w, r = ratio_cent(A, B)
    out['raw'] = {'between': float(b), 'within': float(w), 'ratio': float(r)}
    print(f"  raw     : ratio = {r:.3f}   (between={b:.3f}, within={w:.3f})")

    # L2 (余弦)
    A2, B2 = l2norm(A), l2norm(B)
    b, w, r = ratio_cent(A2, B2)
    out['l2_cosine'] = {'between': float(b), 'within': float(w), 'ratio': float(r)}
    print(f"  L2/cos  : ratio = {r:.3f}   (between={b:.3f}, within={w:.3f})")

    # z-score
    Az, Bz = zscore_all(A, B)
    b, w, r = ratio_cent(Az, Bz)
    out['zscore'] = {'between': float(b), 'within': float(w), 'ratio': float(r)}
    print(f"  z-score : ratio = {r:.3f}   (between={b:.3f}, within={w:.3f})")

    # LDA
    b, w, r = ratio_lda(A, B)
    out['lda'] = {'between': float(b), 'within': float(w), 'ratio': float(r)}
    print(f"  LDA dir : ratio = {r:.3f}   (between={b:.3f}, within={w:.3f})")

    return out


def main():
    results = {}

    # ── 1. 小样本多 seed 稳定性 ──
    print("=" * 70)
    print("1) 小样本 (20 bio + 800 noise) 多 seed 稳定性")
    print("=" * 70)
    seed_rows = []
    for seed in [42, 123, 456]:
        emb_bio, emb_noise = load_small_sample(0, seed=seed)
        b, w, r = ratio_cent(emb_bio, emb_noise)
        seed_rows.append({'seed': seed, 'ratio': float(r),
                          'between': float(b), 'within': float(w)})
        print(f"   seed {seed}: ratio = {r:.3f}")
    results['small_sample_seeds'] = seed_rows

    # ── 2. 全量 增强 ──
    emb_ns2, emb_zwy5, emb_noise_full = load_full_data(0)
    bio_all = np.vstack([emb_ns2, emb_zwy5])
    results['full_bio_vs_noise'] = analyze('全量 bio vs noise', bio_all, emb_noise_full)

    # ── 3. 小样本（seed 42，与图一致）增强 ──
    emb_bio42, emb_noise42 = load_small_sample(0, seed=42)
    results['small_bio_vs_noise'] = analyze('小样本 bio vs noise', emb_bio42, emb_noise42)

    # ── 4. 原型 + 余弦相似度 二分类准确率（能否区分开的直接证据）──
    print("\n" + "=" * 70)
    print("4) 原型 + 余弦相似度 二分类（生物 vs 噪声）准确率")
    print("=" * 70)

    def cosine_proto_acc(A_proto, N_proto, A_test, N_test):
        """用原型中心 + 余弦相似度对测试集二分类"""
        cb = A_proto.mean(0); cb = cb / np.linalg.norm(cb)
        cn = N_proto.mean(0); cn = cn / np.linalg.norm(cn)

        def pred(X):
            X = l2norm(X)
            return (X @ cb) > (X @ cn)

        pred_bio = pred(A_test)
        pred_noise = pred(N_test)
        tp = pred_bio.mean()
        tn = (1 - pred_noise).mean()
        acc = (pred_bio.sum() + (1 - pred_noise).sum()) / (len(A_test) + len(N_test))
        return float(tp), float(tn), float(acc)

    tp, tn, acc = cosine_proto_acc(emb_bio42, emb_noise42, bio_all, emb_noise_full)
    print(f"   小样本原型(20 bio / 800 noise) -> 全量测试(1571 bio / 800 noise):")
    print(f"     bio 召回率 = {tp*100:.1f}%    noise 正确率 = {tn*100:.1f}%    总准确率 = {acc*100:.1f}%")
    results['cosine_proto_small_to_full'] = {'bio_recall': tp, 'noise_acc': tn, 'total_acc': acc}

    def loo_cosine_acc(A, N):
        """全量 LOO：每个样本用其余样本中心 + 余弦相似度分类"""
        A_l = l2norm(A); N_l = l2norm(N)
        cb_all = A_l.mean(0); cn_all = N_l.mean(0)
        n_a, n_n = len(A_l), len(N_l)
        # 生物 LOO（向量化）
        sum_a = A_l.sum(0)
        cb_loo = (sum_a - A_l) / (n_a - 1)
        cb_loo = cb_loo / np.linalg.norm(cb_loo, axis=1, keepdims=True)
        cn_norm = cn_all / np.linalg.norm(cn_all)
        pred_a = (A_l * cb_loo).sum(1) > (A_l * cn_norm).sum(1)
        # 噪声 LOO（向量化）
        sum_n = N_l.sum(0)
        cn_loo = (sum_n - N_l) / (n_n - 1)
        cn_loo = cn_loo / np.linalg.norm(cn_loo, axis=1, keepdims=True)
        cb_norm = cb_all / np.linalg.norm(cb_all)
        pred_n = (N_l * cn_loo).sum(1) > (N_l * cb_norm).sum(1)
        correct = pred_a.sum() + pred_n.sum()
        return float(correct / (n_a + n_n))

    acc_loo = loo_cosine_acc(bio_all, emb_noise_full)
    print(f"   全量 LOO 余弦原型: 总准确率 = {acc_loo*100:.1f}%  (bio {len(bio_all)} / noise {len(emb_noise_full)})")
    results['cosine_proto_full_loo'] = {'total_acc': acc_loo}

    out_json = os.path.join(DST_BASE, 'fold_0', 'separability_deep.json')
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {out_json}")


if __name__ == "__main__":
    main()
