#!/usr/bin/env python3
"""
三中心原型分类：环境噪声 vs ns-2个体 vs zwy-5个体
=================================================
利用已缓存的 embedding，构建三个原型中心：
  - 中心A：ns-2_denoised (PAM 叶猴个体1)
  - 中心B：zwy-5_denoised (PAM 叶猴个体2)
  - 中心C：unknown_pam_noise_800 (PAM 纯环境噪声)

留一法评估三分类准确率。
"""
import os, sys, json
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

SRC_BASE = "experiments/eos_pam/kfold_cv/pam"
DST_BASE = "experiments/eos_pam_prototype"
N_FOLDS = 5

# 三个类的标识（从路径中提取）
CLASSES = {
    'ns-2': 'ns-2_denoised',
    'zwy-5': 'zwy-5_denoised',
    'noise': 'noise',  # 来自 unknown_pam_noise_800.txt
}


def cosine_sim(a, b):
    """a: (N, D), b: (D,) → (N,)"""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b) + 1e-12)
    return a_norm @ b_norm


def load_pam_bio_with_individuals(list_path, emb_cache_path):
    """加载生物集 embedding，并按个体分组
    返回: dict {ind_name: emb_array}, all_emb, all_labels
    """
    # 读取列表，获取每个样本的个体来源
    individuals = []
    with open(list_path) as f:
        for line in f:
            path = line.strip().split('\t')[0]
            parts = path.split('/')
            # 路径格式: dataset/PAM/ns-2_denoised/xxx.wav
            # 或 dataset/PAM/zwy-5_denoised/xxx.wav
            for p in parts:
                if p.endswith('_denoised'):
                    ind = p.replace('_denoised', '')
                    individuals.append(ind)
                    break
            else:
                individuals.append('unknown')

    d = np.load(emb_cache_path)
    emb = d['emb']

    groups = {}
    for ind in set(individuals):
        mask = np.array([i == ind for i in individuals])
        groups[ind] = emb[mask]

    return groups, emb, np.array(individuals)


def loo_3class(emb_ns2, emb_zwy5, emb_noise):
    """三分类留一法原型分类
    对每个样本，排除自己后算中心，然后分到最近的中心
    返回: 每个类的准确率, 混淆矩阵
    """
    n_ns2 = len(emb_ns2)
    n_zwy5 = len(emb_zwy5)
    n_noise = len(emb_noise)

    # 全集中心（用于 LOO 修正）
    mean_ns2 = emb_ns2.mean(axis=0)
    mean_zwy5 = emb_zwy5.mean(axis=0)
    mean_noise = emb_noise.mean(axis=0)

    # 预测结果: 0=ns2, 1=zwy5, 2=noise
    preds_ns2 = np.zeros(n_ns2, dtype=int)
    preds_zwy5 = np.zeros(n_zwy5, dtype=int)
    preds_noise = np.zeros(n_noise, dtype=int)

    # ns-2 样本
    for i in range(n_ns2):
        loo_ns2 = (n_ns2 * mean_ns2 - emb_ns2[i]) / (n_ns2 - 1)
        s_ns2 = cosine_sim(emb_ns2[i:i+1], loo_ns2)[0]
        s_zwy5 = cosine_sim(emb_ns2[i:i+1], mean_zwy5)[0]
        s_noise = cosine_sim(emb_ns2[i:i+1], mean_noise)[0]
        preds_ns2[i] = np.argmax([s_ns2, s_zwy5, s_noise])

    # zwy-5 样本
    for i in range(n_zwy5):
        loo_zwy5 = (n_zwy5 * mean_zwy5 - emb_zwy5[i]) / (n_zwy5 - 1)
        s_ns2 = cosine_sim(emb_zwy5[i:i+1], mean_ns2)[0]
        s_zwy5 = cosine_sim(emb_zwy5[i:i+1], loo_zwy5)[0]
        s_noise = cosine_sim(emb_zwy5[i:i+1], mean_noise)[0]
        preds_zwy5[i] = np.argmax([s_ns2, s_zwy5, s_noise])

    # noise 样本
    for i in range(n_noise):
        loo_noise = (n_noise * mean_noise - emb_noise[i]) / (n_noise - 1)
        s_ns2 = cosine_sim(emb_noise[i:i+1], mean_ns2)[0]
        s_zwy5 = cosine_sim(emb_noise[i:i+1], mean_zwy5)[0]
        s_noise = cosine_sim(emb_noise[i:i+1], loo_noise)[0]
        preds_noise[i] = np.argmax([s_ns2, s_zwy5, s_noise])

    # 计算准确率
    acc_ns2 = float((preds_ns2 == 0).sum() / n_ns2)
    acc_zwy5 = float((preds_zwy5 == 1).sum() / n_zwy5)
    acc_noise = float((preds_noise == 2).sum() / n_noise)
    total_acc = float(
        ((preds_ns2 == 0).sum() + (preds_zwy5 == 1).sum() + (preds_noise == 2).sum())
        / (n_ns2 + n_zwy5 + n_noise))

    # 混淆矩阵 [真实][预测]
    conf = np.zeros((3, 3), dtype=int)
    for i in range(3):
        if i == 0:
            preds = preds_ns2
        elif i == 1:
            preds = preds_zwy5
        else:
            preds = preds_noise
        for j in range(3):
            conf[i, j] = int((preds == j).sum())

    return {
        'acc_ns2': acc_ns2,
        'acc_zwy5': acc_zwy5,
        'acc_noise': acc_noise,
        'total_acc': total_acc,
        'confusion': conf.tolist(),
        'n_ns2': n_ns2,
        'n_zwy5': n_zwy5,
        'n_noise': n_noise,
    }


def fullset_3class(emb_ns2, emb_zwy5, emb_noise):
    """全集中心分类（上界）"""
    mean_ns2 = emb_ns2.mean(axis=0)
    mean_zwy5 = emb_zwy5.mean(axis=0)
    mean_noise = emb_noise.mean(axis=0)

    def classify(emb):
        s0 = cosine_sim(emb, mean_ns2)
        s1 = cosine_sim(emb, mean_zwy5)
        s2 = cosine_sim(emb, mean_noise)
        return np.argmax(np.stack([s0, s1, s2]), axis=0)

    p_ns2 = classify(emb_ns2)
    p_zwy5 = classify(emb_zwy5)
    p_noise = classify(emb_noise)

    n_ns2, n_zwy5, n_noise = len(emb_ns2), len(emb_zwy5), len(emb_noise)
    acc_ns2 = float((p_ns2 == 0).sum() / n_ns2)
    acc_zwy5 = float((p_zwy5 == 1).sum() / n_zwy5)
    acc_noise = float((p_noise == 2).sum() / n_noise)
    total = float(
        ((p_ns2 == 0).sum() + (p_zwy5 == 1).sum() + (p_noise == 2).sum())
        / (n_ns2 + n_zwy5 + n_noise))

    return {
        'acc_ns2': acc_ns2,
        'acc_zwy5': acc_zwy5,
        'acc_noise': acc_noise,
        'total_acc': total,
    }


def similarity_stats(emb_ns2, emb_zwy5, emb_noise):
    """计算各类到各中心的相似度分布"""
    mean_ns2 = emb_ns2.mean(axis=0)
    mean_zwy5 = emb_zwy5.mean(axis=0)
    mean_noise = emb_noise.mean(axis=0)

    stats = {}
    for name, emb in [('ns2', emb_ns2), ('zwy5', emb_zwy5), ('noise', emb_noise)]:
        for cname, center in [('ns2', mean_ns2), ('zwy5', mean_zwy5), ('noise', mean_noise)]:
            sim = cosine_sim(emb, center)
            stats[f'{name}_to_{cname}_mean'] = round(float(sim.mean()), 6)
            stats[f'{name}_to_{cname}_std'] = round(float(sim.std()), 6)

    # 中心之间的相似度
    stats['center_ns2_zwy5'] = round(float(cosine_sim(mean_ns2.reshape(1, -1), mean_zwy5)[0]), 6)
    stats['center_ns2_noise'] = round(float(cosine_sim(mean_ns2.reshape(1, -1), mean_noise)[0]), 6)
    stats['center_zwy5_noise'] = round(float(cosine_sim(mean_zwy5.reshape(1, -1), mean_noise)[0]), 6)

    return stats


def evaluate_fold(fi):
    print(f"\n{'='*60}\n  Fold {fi} [3-Class Prototype]\n{'='*60}")

    src_fold = os.path.join(SRC_BASE, f"fold_{fi}")
    list_dir = os.path.join(src_fold, "lists")
    dst_fold = os.path.join(DST_BASE, f"fold_{fi}")

    # 加载已缓存的 embedding
    # 生物集 (unknown_pam)
    bio_groups, bio_emb, bio_inds = load_pam_bio_with_individuals(
        os.path.join(list_dir, "unknown_pam.txt"),
        os.path.join(dst_fold, "pam_bio_emb.npz"))

    # 环境集 (unknown_pam_noise_800)
    env_d = np.load(os.path.join(dst_fold, "pam_env_emb.npz"))
    emb_noise = env_d['emb']

    emb_ns2 = bio_groups['ns-2']
    emb_zwy5 = bio_groups['zwy-5']

    print(f"  ns-2: {len(emb_ns2)} 样本")
    print(f"  zwy-5: {len(emb_zwy5)} 样本")
    print(f"  noise: {len(emb_noise)} 样本")

    # 留一法
    print(f"\n  ── 留一法 (LOO) 三分类 ──")
    loo_res = loo_3class(emb_ns2, emb_zwy5, emb_noise)
    print(f"    ns-2 准确率:  {loo_res['acc_ns2']:.4f} ({int(loo_res['confusion'][0][0])}/{loo_res['n_ns2']})")
    print(f"    zwy-5 准确率: {loo_res['acc_zwy5']:.4f} ({int(loo_res['confusion'][1][1])}/{loo_res['n_zwy5']})")
    print(f"    noise 准确率: {loo_res['acc_noise']:.4f} ({int(loo_res['confusion'][2][2])}/{loo_res['n_noise']})")
    print(f"    总体准确率:   {loo_res['total_acc']:.4f}")

    print(f"\n    混淆矩阵 (行=真实, 列=预测):")
    print(f"              ns-2   zwy-5  noise")
    labels = ['ns-2', 'zwy-5', 'noise']
    for i, lab in enumerate(labels):
        row = loo_res['confusion'][i]
        print(f"      {lab:6s}  {row[0]:5d}  {row[1]:5d}  {row[2]:5d}")

    # 全集上界
    print(f"\n  ── 全集中心 (上界参考) ──")
    full_res = fullset_3class(emb_ns2, emb_zwy5, emb_noise)
    print(f"    ns-2:  {full_res['acc_ns2']:.4f}")
    print(f"    zwy-5: {full_res['acc_zwy5']:.4f}")
    print(f"    noise: {full_res['acc_noise']:.4f}")
    print(f"    总体:  {full_res['total_acc']:.4f}")

    # 相似度统计
    sim_stats = similarity_stats(emb_ns2, emb_zwy5, emb_noise)
    print(f"\n  中心间余弦相似度:")
    print(f"    ns-2 ↔ zwy-5: {sim_stats['center_ns2_zwy5']:.4f}")
    print(f"    ns-2 ↔ noise: {sim_stats['center_ns2_noise']:.4f}")
    print(f"    zwy-5 ↔ noise: {sim_stats['center_zwy5_noise']:.4f}")

    # 保存
    results = {
        'fold': fi,
        'leave_one_out': loo_res,
        'full_set': full_res,
        'similarity': sim_stats,
    }
    with open(os.path.join(dst_fold, "prototype_3class_results.json"), 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n  Fold {fi} 完成 ✅")
    return results


def aggregate():
    print(f"\n{'='*60}\n  5-Fold 汇总 (3-Class Prototype)\n{'='*60}")

    all_results = []
    for fi in range(N_FOLDS):
        path = os.path.join(DST_BASE, f"fold_{fi}", "prototype_3class_results.json")
        with open(path) as f:
            all_results.append(json.load(f))

    def mean_std(arr):
        return {'mean': round(float(np.mean(arr)), 6),
                'std': round(float(np.std(arr)), 6)}

    summary = {'n_folds': N_FOLDS}

    # LOO 准确率
    acc_keys = ['acc_ns2', 'acc_zwy5', 'acc_noise', 'total_acc']
    summary['leave_one_out'] = {}
    for k in acc_keys:
        vals = [r['leave_one_out'][k] for r in all_results]
        summary['leave_one_out'][k] = mean_std(vals)

    # 平均混淆矩阵
    avg_conf = np.zeros((3, 3))
    for r in all_results:
        avg_conf += np.array(r['leave_one_out']['confusion'])
    avg_conf = avg_conf / N_FOLDS
    summary['leave_one_out']['avg_confusion'] = avg_conf.tolist()

    # 全集上界
    summary['full_set'] = {}
    for k in acc_keys:
        vals = [r['full_set'][k] for r in all_results]
        summary['full_set'][k] = mean_std(vals)

    # 相似度
    sim_keys = ['center_ns2_zwy5', 'center_ns2_noise', 'center_zwy5_noise']
    summary['similarity'] = {}
    for k in sim_keys:
        vals = [r['similarity'][k] for r in all_results]
        summary['similarity'][k] = mean_std(vals)

    with open(os.path.join(DST_BASE, "prototype_3class_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印汇总
    print(f"\n{'指标':<20}{'LOO (mean±std)':<25}{'Full Set (mean±std)':<25}")
    print("-" * 70)
    for k in acc_keys:
        loo_ms = summary['leave_one_out'][k]
        full_ms = summary['full_set'][k]
        print(f"{k:<20}{loo_ms['mean']:.4f} ± {loo_ms['std']:.4f}        {full_ms['mean']:.4f} ± {full_ms['std']:.4f}")

    print(f"\n平均混淆矩阵 (行=真实, 列=预测):")
    print(f"          {'ns-2':>8s} {'zwy-5':>8s} {'noise':>8s}")
    labels = ['ns-2', 'zwy-5', 'noise']
    for i, lab in enumerate(labels):
        row = avg_conf[i]
        print(f"  {lab:6s}  {row[0]:8.1f} {row[1]:8.1f} {row[2]:8.1f}")

    print(f"\n中心间相似度 (mean ± std):")
    for k in sim_keys:
        ms = summary['similarity'][k]
        print(f"  {k:<22s}: {ms['mean']:.4f} ± {ms['std']:.4f}")

    print(f"\n汇总已保存到: {DST_BASE}/prototype_3class_summary.json")
    return summary


def main():
    for fi in range(N_FOLDS):
        evaluate_fold(fi)
    aggregate()


if __name__ == "__main__":
    main()
