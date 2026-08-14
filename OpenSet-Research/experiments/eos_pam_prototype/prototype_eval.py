#!/usr/bin/env python3
"""
原型中心二次推理 (Prototype-based OOD Disambiguation)
======================================================
利用已训练的 EOS 模型提取 embedding，计算两个原型中心：
  - 中心A（生物中心）：未知鸟个体 (unknown_manual) 的 embedding 均值
  - 中心B（环境中心）：纯环境音 (pam_noise_train) 的 embedding 均值

对 realistic mix 中的 OOD 样本，用余弦相似度判定：
  - 离中心A近 → 未知新个体（值得关注）
  - 离中心B近 → 环境噪音（可忽略）

输入：experiments/eos_pam/kfold_cv/pam/fold_{fi}/ 下的模型和列表
输出：experiments/eos_pam_prototype/ 下的中间特征和最终结果
"""
import os, sys, json, argparse
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

import torch, torch.nn as nn, yaml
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

# 原型中心构建源
PROTOTYPE_BIO_FILE = "unknown_manual.txt"      # 中心A：未知鸟个体
PROTOTYPE_ENV_FILE = "pam_noise_train.txt"     # 中心B：纯环境音

# 评估目标
EVAL_FILE = "unknown_mix_realistic.txt"        # realistic mix (含 type 标签)
VAL_FILE = "known_val.txt"                     # 已知类验证集（设阈值用）
TEST_FILE = "known_test.txt"                   # 已知类测试集

# OOD 检测方法 & TPR 目标
OOD_METHOD = "msp"   # msp / entropy / energy
TPR_TARGETS = [0.95, 0.90, 0.85, 0.80]
# ═══════════════════════════════════════


def cosine_sim(a, b):
    """a: (N, D), b: (D,) → (N,)"""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b) + 1e-12)
    return a_norm @ b_norm


def softmax_np(logits):
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


def score_by_method(method, logits):
    """越大越像已知类"""
    if method == "msp":
        return softmax_np(logits).max(axis=1)
    elif method == "entropy":
        p = softmax_np(logits)
        ent = -(p * np.log(p + 1e-12)).sum(axis=1)
        return -ent  # 负熵越大越像已知
    elif method == "energy":
        return np.log(np.exp(logits).sum(axis=1) + 1e-12)
    else:
        raise ValueError(f"unknown method: {method}")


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


def extract_embeddings_and_logits(model, dev, loader):
    """提取 embedding (fc前) 和 logits
    返回: embeddings (N, D), logits (N, C), labels (N,)
    """
    embeddings, logits_list, labels = [], [], []
    model.eval()

    # 注册 hook 拿 bn3 后的 embedding
    hook_output = {}
    def hook_fn(module, input, output):
        hook_output['emb'] = output.detach().cpu().numpy()

    handle = model.bn3.register_forward_hook(hook_fn)

    with torch.no_grad():
        for ft, lb, _ in loader:
            ft = ft.to(dev)
            logits = model(ft)
            embeddings.append(hook_output['emb'].copy())
            logits_list.append(logits.cpu().numpy())
            labels.append(lb.numpy())

    handle.remove()
    return (np.concatenate(embeddings, 0),
            np.concatenate(logits_list, 0),
            np.concatenate(labels, 0))


def load_realistic_mix_with_types(path):
    """加载 realistic mix，返回 paths, labels, types
    格式: path\tlabel\ttype
    """
    paths, labels, types = [], [], []
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                paths.append(parts[0])
                labels.append(int(parts[1]))
                types.append(parts[2])
    return paths, np.array(labels), np.array(types)


def threshold_at_tpr(known_scores, tpr):
    """在已知类分数上设阈值，使 TPR ≈ tpr"""
    return float(np.quantile(known_scores, 1 - tpr))


def evaluate_fold(fi, device_id):
    """对单个 fold 做原型二次推理评估"""
    dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}\n  Fold {fi} [Prototype] on {dev}\n{'='*60}")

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

    # ── 1. 提取所有需要的 embedding & logits ──
    def extract_and_cache(name, list_file):
        cache_path = os.path.join(dst_fold, f"{name}_emb.npz")
        if os.path.exists(cache_path):
            print(f"  加载缓存 {name} ...")
            d = np.load(cache_path)
            return d['emb'], d['logits'], d['labels']
        print(f"  提取 {name} ...")
        ld = mk_loader(os.path.join(list_dir, list_file), af, cf)
        emb, logits, labels = extract_embeddings_and_logits(model, dev, ld)
        np.savez(cache_path, emb=emb, logits=logits, labels=labels)
        print(f"    → {emb.shape[0]} samples, dim={emb.shape[1]}")
        return emb, logits, labels

    # 原型中心构建集
    bio_emb, bio_logits, bio_labels = extract_and_cache("prototype_bio", PROTOTYPE_BIO_FILE)
    env_emb, env_logits, env_labels = extract_and_cache("prototype_env", PROTOTYPE_ENV_FILE)

    # 已知类（设阈值 + 测 CCR）
    val_emb, val_logits, val_labels = extract_and_cache("known_val", VAL_FILE)
    test_emb, test_logits, test_labels = extract_and_cache("known_test", TEST_FILE)

    # realistic mix (OOD 评估目标)
    mix_paths, mix_labels, mix_types = load_realistic_mix_with_types(
        os.path.join(list_dir, EVAL_FILE))
    # 为了提取特征，写一个临时的 2 列列表文件到 list_dir
    tmp_mix_list = os.path.join(list_dir, "_tmp_mix_list.txt")
    with open(tmp_mix_list, 'w') as f:
        for p, l in zip(mix_paths, mix_labels):
            f.write(f"{p}\t{l}\n")
    try:
        mix_emb, mix_logits, _ = extract_and_cache("ood_mix", "_tmp_mix_list.txt")
    finally:
        os.remove(tmp_mix_list)

    # ── 2. 计算原型中心 ──
    center_bio = bio_emb.mean(axis=0)   # 中心A：生物
    center_env = env_emb.mean(axis=0)   # 中心B：环境
    print(f"\n  原型中心维度: {center_bio.shape[0]}")
    print(f"  生物中心样本数: {len(bio_emb)}, 环境中心样本数: {len(env_emb)}")

    # 保存原型中心
    np.savez(os.path.join(dst_fold, "prototypes.npz"),
             center_bio=center_bio, center_env=center_env,
             bio_n=len(bio_emb), env_n=len(env_emb))

    # ── 3. OOD 检测（用已知类 val 设阈值） ──
    val_scores = score_by_method(OOD_METHOD, val_logits)
    test_scores = score_by_method(OOD_METHOD, test_logits)
    mix_scores = score_by_method(OOD_METHOD, mix_logits)

    # 已知类测试集上的正确预测（用于 CCR）
    test_pred = test_logits.argmax(axis=1)
    test_correct = (test_pred == test_labels)

    # ── 4. 对 OOD 样本做原型二次分类 ──
    # 计算所有 mix 样本到两个中心的余弦相似度
    sim_bio = cosine_sim(mix_emb, center_bio)
    sim_env = cosine_sim(mix_emb, center_env)
    proto_pred = (sim_bio > sim_env).astype(int)  # 1=生物(未知个体), 0=环境噪音

    # 保存 mix 的详细结果
    np.savez(os.path.join(dst_fold, "mix_details.npz"),
             sim_bio=sim_bio, sim_env=sim_env,
             proto_pred=proto_pred, ood_score=mix_scores,
             types=mix_types, logits=mix_logits)

    # ── 5. 按 TPR 阈值评估 ──
    results = {}
    results['prototype_info'] = {
        'bio_center_n': int(len(bio_emb)),
        'env_center_n': int(len(env_emb)),
        'emb_dim': int(center_bio.shape[0]),
        'bio_center_source': PROTOTYPE_BIO_FILE,
        'env_center_source': PROTOTYPE_ENV_FILE,
    }
    results['ood_method'] = OOD_METHOD
    results['tpr_results'] = {}

    for tpr in TPR_TARGETS:
        thr = threshold_at_tpr(val_scores, tpr)
        actual_tpr = float(np.mean(test_scores >= thr))
        ccr = float(np.mean(test_correct & (test_scores >= thr)))

        # OOD 样本中被判定为 OOD 的（分数 < 阈值）
        ood_mask = mix_scores < thr
        n_ood = int(ood_mask.sum())
        ood_rate = float(n_ood / max(len(mix_scores), 1))

        # 对 OOD 样本做原型分类
        ood_proto_pred = proto_pred[ood_mask]
        ood_types = mix_types[ood_mask]

        # 按 type 分组统计
        type_stats = {}
        for t in np.unique(mix_types):
            t_mask = ood_types == t
            t_total = int(t_mask.sum())
            t_as_bio = int(ood_proto_pred[t_mask].sum())
            t_as_env = t_total - t_as_bio
            type_stats[t] = {
                'total_in_ood': t_total,
                'classified_as_bio_ind': t_as_bio,
                'classified_as_env_noise': t_as_env,
                'bio_ratio': float(t_as_bio / max(t_total, 1)),
            }

        # 整体原型分类统计
        total_as_bio = int(ood_proto_pred.sum())
        total_as_env = n_ood - total_as_bio

        results['tpr_results'][f"TPR_{tpr:.2f}"] = {
            'threshold': round(thr, 6),
            'actual_TPR': round(actual_tpr, 6),
            'CCR': round(ccr, 6),
            'OOD_total': n_ood,
            'OOD_rate': round(ood_rate, 6),
            'prototype_classification': {
                'as_bio_individual': total_as_bio,
                'as_env_noise': total_as_env,
                'bio_ratio': round(total_as_bio / max(n_ood, 1), 6),
            },
            'per_type': type_stats,
        }

        print(f"\n  TPR={tpr:.2f} (thr={thr:.4f}):")
        print(f"    实际TPR={actual_tpr:.4f}, CCR={ccr:.4f}")
        print(f"    OOD样本数: {n_ood}/{len(mix_scores)} ({ood_rate:.4f})")
        print(f"    原型分类: 生物={total_as_bio}, 环境={total_as_env}")
        for t, s in type_stats.items():
            print(f"      {t}: {s['total_in_ood']} → 生物{s['classified_as_bio_ind']} / 环境{s['classified_as_env_noise']}")

    # 保存 fold 结果
    with open(os.path.join(dst_fold, "prototype_results.json"), 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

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

    summary = {
        'n_folds': N_FOLDS,
        'ood_method': OOD_METHOD,
        'prototype_info': all_results[0]['prototype_info'],
        'tpr_summary': {},
    }

    for tpr in TPR_TARGETS:
        key = f"TPR_{tpr:.2f}"
        metrics = {}
        for r in all_results:
            tr = r['tpr_results'][key]
            for m in ['actual_TPR', 'CCR', 'OOD_rate']:
                metrics.setdefault(m, []).append(tr[m])
            pc = tr['prototype_classification']
            metrics.setdefault('bio_ratio_in_ood', []).append(pc['bio_ratio'])
            # per-type
            for t, s in tr['per_type'].items():
                metrics.setdefault(f'{t}_bio_ratio', []).append(s['bio_ratio'])
                metrics.setdefault(f'{t}_ood_count', []).append(s['total_in_ood'])

        def mean_std(arr):
            return {'mean': round(float(np.mean(arr)), 6),
                    'std': round(float(np.std(arr)), 6)}

        summary['tpr_summary'][key] = {k: mean_std(v) for k, v in metrics.items()}

    # 保存汇总
    with open(os.path.join(DST_BASE, "prototype_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印汇总表
    print(f"\n{'指标':<25}", end="")
    for tpr in TPR_TARGETS:
        print(f"{'TPR='+str(tpr):<20}", end="")
    print()
    print("-" * (25 + 20 * len(TPR_TARGETS)))

    for metric in ['actual_TPR', 'CCR', 'OOD_rate', 'bio_ratio_in_ood']:
        print(f"{metric:<25}", end="")
        for tpr in TPR_TARGETS:
            key = f"TPR_{tpr:.2f}"
            ms = summary['tpr_summary'][key][metric]
            print(f"{ms['mean']:.4f}±{ms['std']:.4f}     ", end="")
        print()

    # per-type bio ratio
    print()
    sample_key = f"TPR_{TPR_TARGETS[0]:.2f}"
    type_keys = [k for k in summary['tpr_summary'][sample_key] if k.endswith('_bio_ratio')]
    for tk in type_keys:
        print(f"{tk:<25}", end="")
        for tpr in TPR_TARGETS:
            key = f"TPR_{tpr:.2f}"
            ms = summary['tpr_summary'][key][tk]
            print(f"{ms['mean']:.4f}±{ms['std']:.4f}     ", end="")
        print()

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
        # 串行跑所有 fold
        for fi in range(N_FOLDS):
            evaluate_fold(fi, args.device)
        aggregate()


if __name__ == "__main__":
    main()
