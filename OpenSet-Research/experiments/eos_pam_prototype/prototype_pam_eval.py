#!/usr/bin/env python3
"""
PAM 原型中心二次推理 (简化版)
================================
两个中心均来自 PAM 设备，消除域迁移：
  - 中心A（生物中心）：unknown_pam.txt (PAM 叶猴声) embedding 均值
  - 中心B（环境中心）：unknown_pam_noise_800.txt (PAM 纯噪声) embedding 均值

评估：留一法 / 直接在两个集合上做最近中心分类，报告准确率。

输入：experiments/eos_pam/kfold_cv/pam/fold_{fi}/ 下的模型和列表
输出：experiments/eos_pam_prototype/ 下的中间特征和最终结果
"""
import os, sys, json, argparse
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

import torch, yaml
from torch.utils.data import DataLoader

from macls.data_utils.collate_fn import collate_fn
from macls.data_utils.featurizer import AudioFeaturizer
from macls.data_utils.reader import MAClsDataset
from macls.models import build_model
from macls.utils.utils import dict_to_object

# ═══════════════ CONFIG ═══════════════
CFG_PATH = "configs/resnet_50_SE_ECA_12class.yml"
SRC_BASE = "experiments/eos_pam/kfold_cv/pam"
DST_BASE = "experiments/eos_pam_prototype"

N_FOLDS = 5
NUM_CLASS = 12
BS = 64

# 两个原型中心（都来自 PAM 设备）
BIO_FILE = "unknown_pam.txt"              # PAM 里的叶猴 → 生物中心
ENV_FILE = "unknown_pam_noise_800.txt"    # PAM 纯噪声 → 环境中心
# ═══════════════════════════════════════


def cosine_sim(a, b):
    """a: (N, D), b: (D,) → (N,)"""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b) + 1e-12)
    return a_norm @ b_norm


def mk_loader(path, af, cf):
    ds = MAClsDataset(data_list_path=path, audio_featurizer=af,
                      mode='eval', **cf.dataset_conf.get('dataset', {}))
    return DataLoader(dataset=ds, collate_fn=collate_fn, batch_size=BS,
                      shuffle=False, drop_last=False, num_workers=4)


def mk_model(dev):
    with open(CFG_PATH) as f:
        cf = dict_to_object(yaml.load(f.read(), Loader=yaml.FullLoader))
    cf.model_conf.model_args.num_class = NUM_CLASS
    af = AudioFeaturizer(feature_method=cf.preprocess_conf.feature_method,
                         use_hf_model=cf.preprocess_conf.get('use_hf_model', False),
                         method_args=cf.preprocess_conf.get('method_args', {}))
    m = build_model(input_size=af.feature_dim, configs=cf)
    m.to(dev)
    return m, cf, af


def extract_embeddings(model, dev, loader):
    """提取 embedding (fc 前的 bn3 输出)
    返回: embeddings (N, D), labels (N,)
    """
    embeddings, labels = [], []
    model.eval()

    hook_output = {}
    def hook_fn(module, input, output):
        hook_output['emb'] = output.detach().cpu().numpy()

    handle = model.bn3.register_forward_hook(hook_fn)

    with torch.no_grad():
        for ft, lb, _ in loader:
            ft = ft.to(dev)
            model(ft)  # 只需要 embedding，logits 不用
            embeddings.append(hook_output['emb'].copy())
            labels.append(lb.numpy())

    handle.remove()
    return np.concatenate(embeddings, 0), np.concatenate(labels, 0)


def extract_and_cache(model, dev, list_path, cache_path, af, cf, name):
    """提取并缓存 embedding"""
    if os.path.exists(cache_path):
        print(f"  加载缓存 {name} ...")
        d = np.load(cache_path)
        return d['emb'], d['labels']
    print(f"  提取 {name} ...")
    ld = mk_loader(list_path, af, cf)
    emb, labels = extract_embeddings(model, dev, ld)
    np.savez(cache_path, emb=emb, labels=labels)
    print(f"    → {emb.shape[0]} samples, dim={emb.shape[1]}")
    return emb, labels


def evaluate_fold(fi, device_id):
    """对单个 fold 做原型分类评估"""
    dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}\n  Fold {fi} [PAM Prototype] on {dev}\n{'='*60}")

    src_fold = os.path.join(SRC_BASE, f"fold_{fi}")
    list_dir = os.path.join(src_fold, "lists")
    dst_fold = os.path.join(DST_BASE, f"fold_{fi}")
    os.makedirs(dst_fold, exist_ok=True)

    # 加载模型
    print("  加载模型 ...")
    model, cf, af = mk_model(dev)
    model.load_state_dict(torch.load(os.path.join(src_fold, "eos_model.pth"),
                                     map_location=dev, weights_only=True))
    print("  模型加载完成")

    # 提取两个集合的 embedding
    bio_emb, bio_labels = extract_and_cache(
        model, dev,
        os.path.join(list_dir, BIO_FILE),
        os.path.join(dst_fold, "pam_bio_emb.npz"),
        af, cf, "pam_bio (unknown_pam)")
    env_emb, env_labels = extract_and_cache(
        model, dev,
        os.path.join(list_dir, ENV_FILE),
        os.path.join(dst_fold, "pam_env_emb.npz"),
        af, cf, "pam_env (unknown_pam_noise_800)")

    # ── 方案1: 留一法 (LOO) 原型分类 ──
    # 对每个样本，用其他所有样本计算中心，然后分类该样本
    print("\n  ── 方案1: 留一法 (Leave-One-Out) 原型分类 ──")

    def loo_classify(emb_all, label_all):
        """emb_all: 全部 N 个样本的 embedding
        label_all: 全部 N 个样本的真实标签 (0=bio, 1=env 无所谓，只看判对判错)
        返回: pred_labels (0=bio, 1=env)
        """
        n = len(emb_all)
        preds = np.zeros(n, dtype=int)
        # 全局均值
        global_mean = emb_all.mean(axis=0)
        for i in range(n):
            # 去掉第 i 个样本后的均值 = (n*mean - x_i) / (n-1)
            loo_mean = (n * global_mean - emb_all[i]) / (n - 1)
            preds[i] = loo_mean  # 先存着，后面再处理
        return preds  # 这个函数不对，下面重写

    # 正确的 LOO：对每个样本 i
    # bio_center = (bio_emb 全体均值 * N_bio - (如果i是bio则bio_emb[i]否则0)) / (N_bio - (i是bio?1:0))
    # env_center 同理
    # 然后比较 sim(i, bio_center) vs sim(i, env_center)

    n_bio = len(bio_emb)
    n_env = len(env_emb)
    bio_mean = bio_emb.mean(axis=0)
    env_mean = env_emb.mean(axis=0)

    # LOO 生物中心：对每个 bio 样本 i，中心 = (n_bio*mean - x_i) / (n_bio-1)
    loo_bio_preds = np.zeros(n_bio, dtype=int)
    for i in range(n_bio):
        loo_bio_center = (n_bio * bio_mean - bio_emb[i]) / (n_bio - 1)
        sb = cosine_sim(bio_emb[i:i+1], loo_bio_center)[0]
        se = cosine_sim(bio_emb[i:i+1], env_mean)[0]
        loo_bio_preds[i] = 1 if sb > se else 0  # 1=生物(正确), 0=环境(错误)

    loo_env_preds = np.zeros(n_env, dtype=int)
    for i in range(n_env):
        loo_env_center = (n_env * env_mean - env_emb[i]) / (n_env - 1)
        sb = cosine_sim(env_emb[i:i+1], bio_mean)[0]
        se = cosine_sim(env_emb[i:i+1], loo_env_center)[0]
        loo_env_preds[i] = 0 if se > sb else 1  # 0=环境(正确), 1=生物(错误)

    loo_bio_acc = float(loo_bio_preds.sum() / n_bio)
    loo_env_acc = float((1 - loo_env_preds).sum() / n_env)  # env_preds=0 是正确
    loo_total_acc = float((loo_bio_preds.sum() + (1 - loo_env_preds).sum()) / (n_bio + n_env))

    print(f"    生物集 (n={n_bio}): 准确率 = {loo_bio_acc:.4f} ({loo_bio_preds.sum()}/{n_bio})")
    print(f"    环境集 (n={n_env}): 准确率 = {loo_env_acc:.4f} ({int((1-loo_env_preds).sum())}/{n_env})")
    print(f"    总体准确率 = {loo_total_acc:.4f}")

    # ── 方案2: 直接用全集中心分类（训练集=测试集，上界） ──
    print("\n  ── 方案2: 全集中心分类 (上界参考) ──")
    sim_bio_to_bio = cosine_sim(bio_emb, bio_mean)
    sim_bio_to_env = cosine_sim(bio_emb, env_mean)
    sim_env_to_bio = cosine_sim(env_emb, bio_mean)
    sim_env_to_env = cosine_sim(env_emb, env_mean)

    full_bio_acc = float((sim_bio_to_bio > sim_bio_to_env).sum() / n_bio)
    full_env_acc = float((sim_env_to_env > sim_env_to_bio).sum() / n_env)
    full_total_acc = float(
        ((sim_bio_to_bio > sim_bio_to_env).sum() + (sim_env_to_env > sim_env_to_bio).sum())
        / (n_bio + n_env))

    print(f"    生物集 (n={n_bio}): 准确率 = {full_bio_acc:.4f}")
    print(f"    环境集 (n={n_env}): 准确率 = {full_env_acc:.4f}")
    print(f"    总体准确率 = {full_total_acc:.4f}")

    # 相似度分布
    print(f"\n  相似度分布 (余弦):")
    print(f"    生物→生物中心: mean={sim_bio_to_bio.mean():.4f} ± {sim_bio_to_bio.std():.4f}")
    print(f"    生物→环境中心: mean={sim_bio_to_env.mean():.4f} ± {sim_bio_to_env.std():.4f}")
    print(f"    环境→生物中心: mean={sim_env_to_bio.mean():.4f} ± {sim_env_to_bio.std():.4f}")
    print(f"    环境→环境中心: mean={sim_env_to_env.mean():.4f} ± {sim_env_to_env.std():.4f}")

    # 两中心之间的余弦相似度
    center_sim = float(cosine_sim(bio_mean.reshape(1, -1), env_mean)[0])
    print(f"\n  两中心余弦相似度: {center_sim:.4f}")

    # ── 保存结果 ──
    results = {
        'fold': fi,
        'bio_source': BIO_FILE,
        'env_source': ENV_FILE,
        'emb_dim': int(bio_emb.shape[1]),
        'n_bio': n_bio,
        'n_env': n_env,
        'center_cosine_sim': round(center_sim, 6),
        'leave_one_out': {
            'bio_acc': round(loo_bio_acc, 6),
            'env_acc': round(loo_env_acc, 6),
            'total_acc': round(loo_total_acc, 6),
        },
        'full_set': {
            'bio_acc': round(full_bio_acc, 6),
            'env_acc': round(full_env_acc, 6),
            'total_acc': round(full_total_acc, 6),
        },
        'similarity_stats': {
            'bio_to_bio_mean': round(float(sim_bio_to_bio.mean()), 6),
            'bio_to_bio_std': round(float(sim_bio_to_bio.std()), 6),
            'bio_to_env_mean': round(float(sim_bio_to_env.mean()), 6),
            'bio_to_env_std': round(float(sim_bio_to_env.std()), 6),
            'env_to_bio_mean': round(float(sim_env_to_bio.mean()), 6),
            'env_to_bio_std': round(float(sim_env_to_bio.std()), 6),
            'env_to_env_mean': round(float(sim_env_to_env.mean()), 6),
            'env_to_env_std': round(float(sim_env_to_env.std()), 6),
        },
    }

    with open(os.path.join(dst_fold, "prototype_results.json"), 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 保存原型中心
    np.savez(os.path.join(dst_fold, "prototypes.npz"),
             center_bio=bio_mean, center_env=env_mean,
             n_bio=n_bio, n_env=n_env)

    print(f"\n  Fold {fi} 完成 ✅")
    return results


def aggregate():
    """汇总 5-fold 结果 (mean ± std)"""
    print(f"\n{'='*60}\n  5-Fold 汇总\n{'='*60}")

    all_results = []
    for fi in range(N_FOLDS):
        path = os.path.join(DST_BASE, f"fold_{fi}", "prototype_results.json")
        with open(path) as f:
            all_results.append(json.load(f))

    def mean_std(arr):
        return {'mean': round(float(np.mean(arr)), 6),
                'std': round(float(np.std(arr)), 6)}

    summary = {'n_folds': N_FOLDS}

    # LOO 结果
    loo_keys = ['bio_acc', 'env_acc', 'total_acc']
    summary['leave_one_out'] = {}
    for k in loo_keys:
        vals = [r['leave_one_out'][k] for r in all_results]
        summary['leave_one_out'][k] = mean_std(vals)

    # 全集结果
    summary['full_set'] = {}
    for k in loo_keys:
        vals = [r['full_set'][k] for r in all_results]
        summary['full_set'][k] = mean_std(vals)

    # 相似度统计
    sim_keys = ['bio_to_bio_mean', 'bio_to_env_mean',
                'env_to_bio_mean', 'env_to_env_mean',
                'center_cosine_sim']
    summary['similarity'] = {}
    for k in sim_keys:
        if k == 'center_cosine_sim':
            vals = [r[k] for r in all_results]
        else:
            vals = [r['similarity_stats'][k] for r in all_results]
        summary['similarity'][k] = mean_std(vals)

    # 保存汇总
    with open(os.path.join(DST_BASE, "prototype_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印汇总表
    print(f"\n{'指标':<25}{'LOO (mean±std)':<25}{'Full Set (mean±std)':<25}")
    print("-" * 75)
    for k in loo_keys:
        loo_ms = summary['leave_one_out'][k]
        full_ms = summary['full_set'][k]
        print(f"{k:<25}{loo_ms['mean']:.4f} ± {loo_ms['std']:.4f}        {full_ms['mean']:.4f} ± {full_ms['std']:.4f}")

    print(f"\n相似度统计 (mean ± std):")
    for k in sim_keys:
        ms = summary['similarity'][k]
        print(f"  {k:<25}: {ms['mean']:.4f} ± {ms['std']:.4f}")

    print(f"\n汇总已保存到: {DST_BASE}/prototype_summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, choices=range(5),
                        help='只运行单个 fold')
    parser.add_argument('--device', type=int, default=0, help='GPU device id')
    parser.add_argument('--aggregate-only', action='store_true',
                        help='只做汇总（所有 fold 结果已存在）')
    args = parser.parse_args()

    if args.aggregate_only:
        aggregate()
        return

    if args.fold is not None:
        evaluate_fold(args.fold, args.device)
    else:
        for fi in range(N_FOLDS):
            evaluate_fold(fi, args.device)
        aggregate()


if __name__ == "__main__":
    main()
