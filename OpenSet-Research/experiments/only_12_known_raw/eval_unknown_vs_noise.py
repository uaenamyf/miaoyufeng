#!/usr/bin/env python3
"""
only_12_known_raw — 未知叶猴叫 vs 环境声 二分类测试
=====================================================
场景: 部署时进来一段音频, 可能是"未知个体的叶猴叫"或"环境噪音(无叶猴)",
      验证现有 12 类模型能否把两者区分开。

正类(叶猴叫): fold_{fi}/lists/unknown_pam.txt    (pam_raw, 未知个体, 1749 条)
负类(环境声): fold_{fi}/lists/unknown_pam_noise_800.txt (pam_noise, 800 条)

指标:
  1) 二分类 AUROC (阈值无关)
  2) 阈值 @ 已知类 TPR=0.95 (用 known_val 选) → 环境声误报率 / 叶猴叫召回率
  3) 阈值 @ 环境声 FPR=0.05 → 叶猴叫召回率 / 已知类保留率
  4) 阈值 @ 环境声 FPR=0.10 → 叶猴叫召回率 / 已知类保留率

输出: fold_{fi}/results_unknown_vs_noise.json + 汇总 markdown
"""
import os, sys, json, argparse
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

import torch  # noqa: F401
from eval_only import (  # noqa: E402
    mk_model, infer, METHODS, NUM_KNOWN, OUT_BASE,
)
from openset_mixed_experiment import (  # noqa: E402
    set_seed, choose_threshold_by_known_tpr, safe_auc, score_by_method,
)

SEED = 42


def load_paths(lists_dir, name):
    """读取列表文件, 返回路径列表 (去掉 label 列)"""
    p = os.path.join(lists_dir, name)
    if not os.path.isfile(p):
        print(f"  ❌ missing {p}")
        return None
    paths = []
    with open(p) as f:
        for l in f:
            l = l.strip()
            if l:
                paths.append(l.split('\t')[0])
    return paths


def write_tmp_list(paths, out_path, label=-1):
    with open(out_path, 'w') as f:
        for p in paths:
            f.write(f"{p}\t{label}\n")


def eval_fold(fi, device_id):
    dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    fold_dir = os.path.join(OUT_BASE, f"fold_{fi}")
    lists_dir = os.path.join(fold_dir, "lists")
    models_dir = os.path.join(fold_dir, "models")

    print(f"\n{'='*60}\n  [unknown叶猴叫 vs 环境声] fold {fi}\n{'='*60}")

    set_seed(SEED + fi)
    model_ce, cf, af = mk_model(dev)
    model_eos, _, _ = mk_model(dev)

    ce_path = os.path.join(models_dir, "ce_model.pth")
    eos_path = os.path.join(models_dir, "eos_model.pth")
    if not os.path.isfile(ce_path) or not os.path.isfile(eos_path):
        print(f"  ❌ model missing in {models_dir}")
        return None
    model_ce.load_state_dict(torch.load(ce_path, map_location=dev, weights_only=True))
    model_eos.load_state_dict(torch.load(eos_path, map_location=dev, weights_only=True))
    print("  ✅ CE / EOS models loaded")

    # 正类: 未知叶猴叫 (pam_raw)
    monkey_paths = load_paths(lists_dir, "unknown_pam.txt")
    # 负类: 环境声 (pam_noise_800)
    env_paths = load_paths(lists_dir, "unknown_pam_noise_800.txt")
    if monkey_paths is None or env_paths is None:
        return None
    print(f"  叶猴叫(pam_raw)={len(monkey_paths)}  环境声(pam_noise)={len(env_paths)}")

    monkey_list = os.path.join(lists_dir, "unknown_vs_noise_monkey.txt")
    env_list = os.path.join(lists_dir, "unknown_vs_noise_env.txt")
    write_tmp_list(monkey_paths, monkey_list, label=-1)
    write_tmp_list(env_paths, env_list, label=-1)

    fold_result = {"fold": fi, "n_monkey": len(monkey_paths), "n_env": len(env_paths)}
    for model, mname in [(model_ce, "CE"), (model_eos, "EOS")]:
        print(f"\n  [{mname}] infer ...")
        val_logits, _ = infer(model, dev, os.path.join(lists_dir, "known_val.txt"), cf, af)
        monkey_logits, _ = infer(model, dev, monkey_list, cf, af)
        env_logits, _ = infer(model, dev, env_list, cf, af)

        mres = {}
        for method in METHODS:
            val_scores = score_by_method(method, val_logits, 1.0, None, None)
            monkey_scores = score_by_method(method, monkey_logits, 1.0, None, None)
            env_scores = score_by_method(method, env_logits, 1.0, None, None)
            if val_scores is None or monkey_scores is None or env_scores is None:
                continue

            # 1) 二分类 AUROC (叶猴叫=1, 环境声=0)
            y = np.concatenate([np.ones(len(monkey_scores)), np.zeros(len(env_scores))])
            s = np.concatenate([monkey_scores, env_scores])
            auroc = safe_auc(y, s)

            # 2) 阈值 @ 已知类 TPR=0.95
            thr = choose_threshold_by_known_tpr(val_scores, target_known_tpr=0.95)
            monkey_recall_t95 = float(np.mean(monkey_scores >= thr))
            env_fpr_t95 = float(np.mean(env_scores >= thr))   # 环境声被当成叶猴叫
            known_retain_t95 = float(np.mean(val_scores >= thr))

            # 3) 固定环境声 FPR=0.05 / 0.10
            m05 = {}
            m10 = {}
            for target_fpr in [0.05, 0.10]:
                thr_env = np.quantile(env_scores, 1.0 - target_fpr)
                key = f"fpr{int(target_fpr*100)}"
                m05[key] = {
                    "monkey_recall": float(np.mean(monkey_scores >= thr_env)),
                    "known_retain": float(np.mean(val_scores >= thr_env)),
                }
                m10[key] = m05[key]
            # 分开存
            res = {
                "AUROC": auroc,
                "thr_known_tpr095": float(thr),
                "monkey_recall@knownTPR0.95": monkey_recall_t95,
                "env_FPR@knownTPR0.95": env_fpr_t95,
                "known_retain@knownTPR0.95": known_retain_t95,
            }
            thr_env = np.quantile(env_scores, 0.95)
            res["monkey_recall@envFPR0.05"] = float(np.mean(monkey_scores >= thr_env))
            res["known_retain@envFPR0.05"] = float(np.mean(val_scores >= thr_env))
            thr_env = np.quantile(env_scores, 0.90)
            res["monkey_recall@envFPR0.10"] = float(np.mean(monkey_scores >= thr_env))
            res["known_retain@envFPR0.10"] = float(np.mean(val_scores >= thr_env))
            thr_env = np.quantile(env_scores, 0.80)
            res["monkey_recall@envFPR0.20"] = float(np.mean(monkey_scores >= thr_env))
            res["known_retain@envFPR0.20"] = float(np.mean(val_scores >= thr_env))

            mres[method] = res
            print(f"    {method:>8}: AUROC={auroc:.4f} | @已知TPR0.95: "
                  f"环境声FPR={env_fpr_t95:.4f}, 叶猴叫召回={monkey_recall_t95:.4f} "
                  f"| @环境声FPR0.05: 叶猴叫召回={res['monkey_recall@envFPR0.05']:.4f}, "
                  f"已知保留={res['known_retain@envFPR0.05']:.4f}")
        fold_result[mname] = mres

    out = os.path.join(fold_dir, "results_unknown_vs_noise.json")
    with open(out, 'w') as f:
        json.dump(fold_result, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  ✅ {out}")
    return fold_result


def aggregate():
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))
    n_folds = 0
    for fi in range(5):
        p = os.path.join(OUT_BASE, f"fold_{fi}", "results_unknown_vs_noise.json")
        if not os.path.isfile(p):
            continue
        n_folds += 1
        with open(p) as f:
            fr = json.load(f)
        for mname in ["CE", "EOS"]:
            for method, m in fr.get(mname, {}).items():
                for k, v in m.items():
                    if isinstance(v, (int, float)):
                        agg[mname][f"{method}_{k}"].append(v)

    lines = ["# 未知叶猴叫 vs 环境声 — 二分类测试 (5-fold Mean±Std)\n",
             "> 正类(叶猴叫): unknown_pam.txt (pam_raw, 未知个体) \n"
             "> 负类(环境声): unknown_pam_noise_800.txt (pam_noise, 与训练互斥)\n",
             f"> 聚合 {n_folds}/5 折\n"]
    for mname in ["CE", "EOS"]:
        lines.append(f"\n## {mname} Model\n")
        lines.append("| Method | AUROC | @已知TPR0.95: 环境声FPR | @已知TPR0.95: 叶猴叫召回 | "
                     "@环境声FPR0.05: 叶猴叫召回 | @环境声FPR0.05: 已知保留 | "
                     "@环境声FPR0.10: 叶猴叫召回 | @环境声FPR0.10: 已知保留 | "
                     "@环境声FPR0.20: 叶猴叫召回 | @环境声FPR0.20: 已知保留 |")
        lines.append("|:------:|:-----:|:-----------------------:|:----------------------:|"
                     ":-----------------------:|:----------------------:|"
                     ":-----------------------:|:----------------------:|"
                     ":-----------------------:|:----------------------:|")
        for method in METHODS:
            def f(k):
                vals = agg[mname][f"{method}_{k}"]
                return f"{np.mean(vals)*100:.1f}±{np.std(vals)*100:.1f}" if vals else "N/A"
            lines.append(f"| {method.upper()} | {f('AUROC')} | {f('env_FPR@knownTPR0.95')} | "
                         f"{f('monkey_recall@knownTPR0.95')} | {f('monkey_recall@envFPR0.05')} | "
                         f"{f('known_retain@envFPR0.05')} | {f('monkey_recall@envFPR0.10')} | "
                         f"{f('known_retain@envFPR0.10')} | {f('monkey_recall@envFPR0.20')} | "
                         f"{f('known_retain@envFPR0.20')} |")
        lines.append("")
    lines.append("\n## 说明\n")
    lines.append("- **AUROC**: 叶猴叫 vs 环境声 二分类 (阈值无关), 越接近 100% 区分越可靠\n")
    lines.append("- **@已知TPR0.95**: 用 known_val 选阈值, 保持 95% 已知个体被接受时的表现\n")
    lines.append("- **@环境声FPR0.05/0.10/0.20**: 固定环境声误报率(5%/10%/20%)时, 能抓住多少叶猴叫\n")
    md = '\n'.join(lines)
    out = os.path.join(OUT_BASE, "result_unknown_vs_noise.md")
    with open(out, 'w') as f:
        f.write(md)
    print(md)
    print(f"\n✅ 汇总已保存: {out}")


def main():
    parser = argparse.ArgumentParser(description="unknown monkey vs noise binary test")
    parser.add_argument('--fold', type=int, choices=[0, 1, 2, 3, 4])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--aggregate', action='store_true')
    args = parser.parse_args()

    if args.aggregate:
        aggregate()
        return
    if args.fold is not None:
        eval_fold(args.fold, args.device)
    else:
        for fi in range(5):
            eval_fold(fi, args.device)
        aggregate()


if __name__ == '__main__':
    main()
