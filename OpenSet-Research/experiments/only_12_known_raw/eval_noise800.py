#!/usr/bin/env python3
"""
only_12_known_raw — 环境噪音 OOD 评估 (800 测试负样本)
=========================================================
对每个 fold:
  known   = known_test.txt          (12 个已知类)
  val     = known_val.txt           (用于选择阈值)
  unknown = unknown_pam_noise_800.txt (800 条 PAM 环境噪音, 与训练 3200 互斥)

计算 CE / EOS 模型在 msp / entropy / energy 三种方法下的:
  AUROC, FPR95, AU_OSCR, unknown_reject_rate, known_reject_rate
输出 per-fold JSON 并打印汇总 (mean ± std).
"""
import os, sys, json, argparse
import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

from eval_only import (  # noqa: E402  (复用 only_12_known_raw 的评估函数)
    mk_model, infer, evaluate_ood, METHODS, DEFAULT_TPR,
)
from openset_mixed_experiment import set_seed  # noqa: E402

OUT_BASE = "experiments/only_12_known_raw"
NUM_KNOWN = 12
SEED = 42


def eval_fold_noise800(fi, device_id, target_tpr=DEFAULT_TPR):
    dev = torch_device(device_id)
    fold_dir = os.path.join(OUT_BASE, f"fold_{fi}")
    lists_dir = os.path.join(fold_dir, "lists")
    models_dir = os.path.join(fold_dir, "models")

    print(f"\n{'='*60}")
    print(f"  [noise800] Evaluating fold {fi} (TPR={target_tpr:.2f})")
    print(f"{'='*60}")

    set_seed(SEED + fi)
    model_ce, cf, af = mk_model(dev)
    model_eos, _, _ = mk_model(dev)

    model_ce.load_state_dict(torch.load(os.path.join(models_dir, "ce_model.pth"),
                                        map_location=dev, weights_only=True))
    model_eos.load_state_dict(torch.load(os.path.join(models_dir, "eos_model.pth"),
                                         map_location=dev, weights_only=True))
    print("  ✅ CE / EOS models loaded")

    known_label_ids = list(range(NUM_KNOWN))

    # 800 环境噪音未知集合
    unk_path = os.path.join(lists_dir, "unknown_pam_noise_800.txt")
    if not os.path.isfile(unk_path):
        print(f"  ❌ missing {unk_path}")
        return None
    n_unk = sum(1 for l in open(unk_path) if l.strip())
    print(f"  unknown (noise800): {n_unk}")

    for model, model_name in [(model_ce, "CE"), (model_eos, "EOS")]:
        print(f"\n  [{model_name}] Extracting embeddings ...")

        val_logits, val_labels = infer(model, dev, os.path.join(lists_dir, "known_val.txt"), cf, af)
        test_logits, test_labels = infer(model, dev, os.path.join(lists_dir, "known_test.txt"), cf, af)
        unk_logits, unk_labels = infer(model, dev, unk_path, cf, af)

        eval_results = evaluate_ood(
            test_logits, test_labels,
            val_logits, val_labels,
            unk_logits, unk_labels,
            known_label_ids,
            n_unknown_manual=0,
            n_unknown_pam=0,
            target_tpr=target_tpr,
        )

        fold_result = {
            "fold": fi,
            "model": model_name,
            "n_known_test": len(test_labels),
            "n_unknown": n_unk,
            "eval": eval_results,
        }

        result_path = os.path.join(fold_dir, f"results_noise800_{model_name.lower()}_tpr{target_tpr:.2f}.json")
        with open(result_path, 'w') as f:
            json.dump(fold_result, f, indent=2, ensure_ascii=False, default=str)

        print(f"  [{model_name}] Fold {fi} noise800 summary:")
        for method in METHODS:
            if method in eval_results and "error" not in eval_results[method]:
                r = eval_results[method]
                print(f"    {method:>8}: AUROC={r['AUROC']:.4f} FPR95={r['FPR95']:.4f} "
                      f"AU_OSCR={r['OSCR']['AU_OSCR']:.4f} URR={r['unknown_reject_rate']:.4f}")

    return True


def aggregate_noise800(target_tpr):
    """Aggregate all folds: mean ± std of AUROC / AU_OSCR."""
    print(f"\n{'='*60}")
    print(f"  noise800 汇总 (TPR={target_tpr:.2f})")
    print(f"{'='*60}")

    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))

    for fi in range(5):
        for model_name in ["CE", "EOS"]:
            rp = os.path.join(OUT_BASE, f"fold_{fi}",
                              f"results_noise800_{model_name.lower()}_tpr{target_tpr:.2f}.json")
            if not os.path.isfile(rp):
                print(f"  ⚠️  fold_{fi} {model_name} 结果缺失")
                continue
            with open(rp) as f:
                fr = json.load(f)
            for method, m in fr.get("eval", {}).items():
                if "error" in m:
                    continue
                agg[model_name][f"{method}_AUROC"].append(m["AUROC"])
                agg[model_name][f"{method}_AU_OSCR"].append(m["OSCR"]["AU_OSCR"])
                agg[model_name][f"{method}_FPR95"].append(m["FPR95"])
                agg[model_name][f"{method}_URR"].append(m["unknown_reject_rate"])

    summary = {"scenario": "only_12_known_raw_noise800", "target_tpr": target_tpr, "n_folds": 5, "results": {}}
    for model_name in ["CE", "EOS"]:
        if model_name not in agg:
            continue
        summary["results"][model_name] = {}
        print(f"\n  [{model_name}]")
        for key, vals in agg[model_name].items():
            if len(vals) != 5:
                print(f"  ⚠️  {model_name}.{key}: 只有 {len(vals)}/5 folds")
            mean, std = float(np.mean(vals)), float(np.std(vals))
            summary["results"][model_name][key] = {
                "mean": round(mean, 6), "std": round(std, 6),
                "values": [round(v, 6) for v in vals],
            }
        for method in METHODS:
            a = summary["results"][model_name].get(f"{method}_AUROC")
            o = summary["results"][model_name].get(f"{method}_AU_OSCR")
            f95 = summary["results"][model_name].get(f"{method}_FPR95")
            if a and o:
                print(f"    {method:>8}: AUROC={a['mean']:.4f}±{a['std']:.4f}  "
                      f"AU_OSCR={o['mean']:.4f}±{o['std']:.4f}  "
                      f"FPR95={f95['mean']:.4f}±{f95['std']:.4f}")

    out = os.path.join(OUT_BASE, f"summary_noise800_tpr{target_tpr:.2f}.json")
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  ✅ 汇总已保存: {out}")


def torch_device(device_id):
    import torch
    return torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")


def main():
    import torch  # noqa: F401  (确保 import)
    parser = argparse.ArgumentParser(description="only_12_known_raw: noise800 eval")
    parser.add_argument('--fold', type=int, required=True, choices=[0, 1, 2, 3, 4])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--tpr', type=float, default=DEFAULT_TPR)
    args = parser.parse_args()
    eval_fold_noise800(args.fold, args.device, target_tpr=args.tpr)
    aggregate_noise800(args.tpr)


if __name__ == '__main__':
    main()
