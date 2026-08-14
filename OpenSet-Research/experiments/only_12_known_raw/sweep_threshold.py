#!/usr/bin/env python3
"""
only_12_known_raw — 阈值敏感性分析（单fold）
参考主实验 sweep 的格式与指标定义。

评估设置:
  - unknown 集合: unknown_mix.txt (manual[ns-2+zwy-5] + pam_raw)
    ⚠ 不含 pam_noise_800 测试负类（用户明确要求不纳入评估）
  - 指标: AUROC, OSCR_proxy@TPR, KnownRej, UnkRej, KnownAccWithReject, FPR95
  - OSCR_proxy = 0.5 * (known_acc_with_reject + unknown_reject_rate)  ← 与 eos_core 一致
  - 阈值用 known_val 校准, known_test 评估
"""
import argparse
import json
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

import torch

from openset_mixed_experiment import (
    set_seed, choose_threshold_by_known_tpr, compute_fpr95,
    safe_auc, score_by_method, build_known_prediction,
)
from eval_only import mk_model, infer, OUT_BASE, NUM_KNOWN, SEED

TARGET_TPRS = [0.95, 0.90, 0.85, 0.80]
METHODS = ["msp", "entropy", "energy"]
ETEMP = 1.0
# unknown 中 manual(pam_raw的ns-2/zwy-5) 在前, pam_raw 在后 (与 unknown_mix.txt 顺序一致)
UNKNOWN_FILE = "unknown_mix.txt"


def evaluate_threshold(
    known_test_scores, unknown_scores,
    known_test_labels, known_test_pred,
    threshold,
):
    """特定阈值下的评估 (与 eos_core 的 evaluate_threshold 一致)"""
    known_accept = known_test_scores >= threshold
    unknown_accept = unknown_scores >= threshold
    known_correct = known_test_pred == known_test_labels

    known_acc_closed = float(np.mean(known_correct))
    known_acc_with_reject = float(np.mean(known_correct & known_accept))
    known_reject_rate = float(np.mean(~known_accept))
    unknown_reject_rate = float(np.mean(~unknown_accept))

    y_true = np.concatenate([
        np.zeros(len(known_test_scores), dtype=np.int32),
        np.ones(len(unknown_scores), dtype=np.int32),
    ])
    y_score = np.concatenate([-known_test_scores, -unknown_scores])
    auroc = safe_auc(y_true, y_score)
    fpr95 = compute_fpr95(y_true, y_score)

    oscr_proxy = float(0.5 * (known_acc_with_reject + unknown_reject_rate))

    return {
        "threshold": float(threshold),
        "actual_known_tpr": float(np.mean(known_accept)),
        "known_acc_closed": known_acc_closed,
        "known_acc_with_reject": known_acc_with_reject,
        "known_reject_rate": known_reject_rate,
        "unknown_reject_rate": unknown_reject_rate,
        "AUROC": auroc,
        "FPR95": fpr95,
        "OSCR_proxy": oscr_proxy,
    }


def evaluate_by_type(
    known_test_scores, unknown_scores,
    known_test_labels, known_test_pred,
    threshold, n_manual, n_pam,
):
    """分类型评估 (manual / pam_raw / overall)"""
    result = {}
    known_correct = known_test_pred == known_test_labels
    known_acc_with_reject = float(np.mean(known_correct & (known_test_scores >= threshold)))

    type_specs = [("manual", 0, n_manual), ("pam", n_manual, n_manual + n_pam)]
    for type_name, s, e in type_specs:
        usub = unknown_scores[s:e]
        unknown_reject = usub < threshold
        y_true = np.concatenate([
            np.zeros(len(known_test_scores), dtype=np.int32),
            np.ones(len(usub), dtype=np.int32),
        ])
        y_score = np.concatenate([-known_test_scores, -usub])
        result[type_name] = {
            "total": e - s,
            "unknown_reject_rate": float(np.mean(unknown_reject)),
            "AUROC": safe_auc(y_true, y_score),
            "FPR95": compute_fpr95(y_true, y_score),
            "OSCR_proxy": float(0.5 * (known_acc_with_reject + np.mean(unknown_reject))),
        }

    result["overall"] = {
        "total": len(unknown_scores),
        "unknown_reject_rate": float(np.mean(unknown_scores < threshold)),
    }
    return result


def eval_fold_sweep(fi, device_id):
    dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    fold_dir = os.path.join(OUT_BASE, f"fold_{fi}")
    lists_dir = os.path.join(fold_dir, "lists")
    models_dir = os.path.join(fold_dir, "models")

    print(f"\n{'='*70}")
    print(f"  Fold {fi} 阈值敏感性分析 (unknown=unknown_mix: manual+pam_raw)")
    print(f"{'='*70}")

    set_seed(SEED + fi)
    model_ce, cf, af = mk_model(dev)
    model_eos, _, _ = mk_model(dev)

    for mt, m in [("ce", model_ce), ("eos", model_eos)]:
        mp = os.path.join(models_dir, f"{mt}_model.pth")
        if not os.path.isfile(mp):
            print(f"  ❌ {mt} model not found: {mp}")
            return
        m.load_state_dict(torch.load(mp, map_location=dev, weights_only=True))
        print(f"  ✅ {mt.upper()} model loaded")

    # unknown_mix 中 manual / pam_raw 数量 (顺序: manual 在前)
    n_manual = 0
    n_pam = 0
    with open(os.path.join(lists_dir, UNKNOWN_FILE)) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            p = parts[0]
            if "/features_eos/pam_raw/" in p:
                n_pam += 1
            else:
                n_manual += 1
    print(f"  unknown 构成: manual(ns-2+zwy-5)={n_manual}, pam_raw={n_pam}")

    known_label_ids = list(range(NUM_KNOWN))

    out = {}
    for mt, m in [("ce", model_ce), ("eos", model_eos)]:
        print(f"\n  --- {mt.upper()} ---")

        # 每个模型分别推理 logits
        val_logits, val_labels = infer(m, dev, os.path.join(lists_dir, "known_val.txt"), cf, af)
        test_logits, test_labels = infer(m, dev, os.path.join(lists_dir, "known_test.txt"), cf, af)
        unk_logits, _ = infer(m, dev, os.path.join(lists_dir, UNKNOWN_FILE), cf, af)
        print(f"  val={val_logits.shape[0]} test={test_logits.shape[0]} unknown={unk_logits.shape[0]}")

        known_pred = build_known_prediction(test_logits, known_label_ids)
        model_results = {}
        for method in METHODS:
            val_scores = score_by_method(method, val_logits, ETEMP, None, None)
            test_scores = score_by_method(method, test_logits, ETEMP, None, None)
            unknown_scores = score_by_method(method, unk_logits, ETEMP, None, None)

            tpr_results = {}
            for target_tpr in TARGET_TPRS:
                threshold = choose_threshold_by_known_tpr(val_scores, target_known_tpr=target_tpr)
                metrics = evaluate_threshold(
                    test_scores, unknown_scores, test_labels, known_pred, threshold,
                )
                by_type = evaluate_by_type(
                    test_scores, unknown_scores, test_labels, known_pred,
                    threshold, n_manual, n_pam,
                )
                metrics["by_type"] = by_type
                tpr_results[f"tpr_{target_tpr:.2f}"] = metrics
                print(f"      {method:>7} TPR={target_tpr:.2f}: θ={threshold:.4f} "
                      f"AUROC={metrics['AUROC']:.4f} OSCR_proxy={metrics['OSCR_proxy']:.4f} "
                      f"KRR={metrics['known_reject_rate']:.4f} URR={metrics['unknown_reject_rate']:.4f}")
            model_results[method] = tpr_results

        out[mt] = model_results

        # 保存该模型结果
        save_dir = os.path.join(fold_dir, "threshold_sweep")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"sweep_{mt}.json")
        with open(save_path, "w") as f:
            json.dump({"fold": fi, "model": mt, "results": model_results},
                      f, indent=2, ensure_ascii=False)
        print(f"  ✓ {mt.upper()} 结果已保存: {save_path}")

    return out


def main():
    parser = argparse.ArgumentParser(description="only_12_known_raw: threshold sweep single fold")
    parser.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    eval_fold_sweep(args.fold, args.device)


if __name__ == "__main__":
    main()
