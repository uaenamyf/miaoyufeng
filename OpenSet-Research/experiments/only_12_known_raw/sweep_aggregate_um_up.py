#!/usr/bin/env python3
"""
only_12_known_raw — U-M(manual) / U-P(pam) 子集阈值敏感性聚合
==============================================================
从 fold_{i}/threshold_sweep/sweep_{ce,eos}.json 提取数据:
  - U-M (manual): AUROC/OSCR_proxy/URR 来自 by_type.manual, KRR/KAwR 来自全局
  - U-P (pam):    AUROC/OSCR_proxy/URR 来自 by_type.pam,    KRR/KAwR 来自全局

输出: experiments/only_12_known_raw/result_U-M_U-P.md
"""
import json
import os
from collections import defaultdict

import numpy as np

OUT_BASE = "experiments/only_12_known_raw"
FOLDS = [0, 1, 2, 3, 4]
MODELS = ["ce", "eos"]
METHODS = ["msp", "entropy", "energy"]
TPRS = [0.95, 0.90, 0.85, 0.80]
SUBSETS = ["manual", "pam"]  # U-M / U-P


def load_all_results():
    all_data = {fold: {"models": {}} for fold in FOLDS}
    for fold in FOLDS:
        for model in MODELS:
            path = os.path.join(OUT_BASE, f"fold_{fold}", "threshold_sweep", f"sweep_{model}.json")
            if os.path.isfile(path):
                with open(path) as f:
                    data = json.load(f)
                all_data[fold]["models"][model] = data["results"]
                print(f"  ✓ Loaded {model.upper()} fold {fold}")
            else:
                print(f"  [WARN] missing: {path}")
    return all_data


def compute_stats(values):
    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "values": values,
    }


def aggregate_by_subset(all_data):
    """对每个 unknown 子集 (manual/pam) 聚合 5-fold 指标"""
    results = {}  # subset -> model -> method -> tpr_key -> stats
    for subset in SUBSETS:
        results[subset] = {}
        for model in MODELS:
            results[subset][model] = {}
            for method in METHODS:
                results[subset][model][method] = {}
                for tpr in TPRS:
                    tpr_key = f"tpr_{tpr:.2f}"
                    mv = defaultdict(list)
                    for fold, data in all_data.items():
                        if model not in data["models"] or method not in data["models"][model]:
                            continue
                        if tpr_key not in data["models"][model][method]:
                            continue
                        m = data["models"][model][method][tpr_key]
                        bt = m["by_type"][subset]
                        mv["AUROC"].append(bt["AUROC"])
                        mv["OSCR_proxy"].append(bt["OSCR_proxy"])
                        mv["known_reject_rate"].append(m["known_reject_rate"])
                        mv["unknown_reject_rate"].append(bt["unknown_reject_rate"])
                        mv["known_acc_with_reject"].append(m["known_acc_with_reject"])
                    stats = {k: compute_stats(v) for k, v in mv.items() if v}
                    results[subset][model][method][tpr_key] = stats
    return results


def pct(v):
    return v * 100.0


def build_md(results):
    lines = []
    lines.append("# Threshold Sensitivity Analysis — U-M / U-P Unknown Subsets")
    lines.append("")
    lines.append("> 数据集: only_12_known_raw (12 已知个体, labels 0-11)")
    lines.append("> 未知集: U-M = manual (手持录音, ns-2 + zwy-5, 708 条), "
                 "U-P = pam (PAM 设备录音, pam_raw, 1749 条)")
    lines.append("> 指标: 5 折交叉验证均值 ± 标准差; "
                 "OSCRproxy@TPR = 0.5 × (Known acc with reject + Unknown rejection rate)")
    lines.append("")

    subset_names = {"manual": "U-M (Manual)", "pam": "U-P (PAM)"}
    for subset in SUBSETS:
        lines.append(f"## {subset_names[subset]}")
        lines.append("")
        for model, model_name in [("ce", "CE"), ("eos", "EOS")]:
            lines.append(f"### {model_name} Model")
            lines.append("")
            lines.append("| Method | TPR | AUROC(%) | OSCRproxy@TPR(%) | "
                         "Known rejection rate(%) | Unknown rejection rate(%) | "
                         "Known acc with reject(%) |")
            lines.append("|:------:|:---:|:--------:|:----------------:|"
                         ":-----------------------:|:------------------------:|"
                         ":------------------------:|")
            for method in METHODS:
                for tpr in TPRS:
                    tpr_key = f"tpr_{tpr:.2f}"
                    s = results[subset][model][method][tpr_key]
                    line = (f"| {method.upper()} | {tpr:.2f} | "
                            f"{pct(s['AUROC']['mean']):.1f}±{pct(s['AUROC']['std']):.1f} | "
                            f"{pct(s['OSCR_proxy']['mean']):.1f}±{pct(s['OSCR_proxy']['std']):.1f} | "
                            f"{pct(s['known_reject_rate']['mean']):.1f}±{pct(s['known_reject_rate']['std']):.1f} | "
                            f"{pct(s['unknown_reject_rate']['mean']):.1f}±{pct(s['unknown_reject_rate']['std']):.1f} | "
                            f"{pct(s['known_acc_with_reject']['mean']):.1f}±{pct(s['known_acc_with_reject']['std']):.1f} |")
                    lines.append(line)
            lines.append("")
    return "\n".join(lines)


def print_tables(results):
    """终端打印表格"""
    subset_names = {"manual": "U-M (Manual)", "pam": "U-P (PAM)"}
    for subset in SUBSETS:
        print(f"\n{'='*120}")
        print(f"  {subset_names[subset]} — 5-Fold Mean ± Std")
        print(f"{'='*120}")
        for model, model_name in [("ce", "CE"), ("eos", "EOS")]:
            print(f"\n  {model_name} Model")
            print(f"  {'Method':<10} {'TPR':<6} {'AUROC(%)':<16} {'OSCRproxy@TPR(%)':<20} "
                  f"{'KRR(%)':<20} {'URR(%)':<20} {'KAwR(%)':<20}")
            for method in METHODS:
                for tpr in TPRS:
                    tpr_key = f"tpr_{tpr:.2f}"
                    s = results[subset][model][method][tpr_key]
                    print(f"  {method:<10} {tpr:<6.2f} "
                          f"{pct(s['AUROC']['mean']):.1f}±{pct(s['AUROC']['std']):.1f}   "
                          f"{pct(s['OSCR_proxy']['mean']):.1f}±{pct(s['OSCR_proxy']['std']):.1f}   "
                          f"{pct(s['known_reject_rate']['mean']):.1f}±{pct(s['known_reject_rate']['std']):.1f}   "
                          f"{pct(s['unknown_reject_rate']['mean']):.1f}±{pct(s['unknown_reject_rate']['std']):.1f}   "
                          f"{pct(s['known_acc_with_reject']['mean']):.1f}±{pct(s['known_acc_with_reject']['std']):.1f}")


def main():
    print("加载 5-fold sweep 结果...")
    all_data = load_all_results()
    results = aggregate_by_subset(all_data)
    print_tables(results)

    md = build_md(results)
    out_path = os.path.join(OUT_BASE, "result_U-M_U-P.md")
    with open(out_path, "w") as f:
        f.write(md + "\n")
    print(f"\n  ✓ 结果已保存: {out_path}")


if __name__ == "__main__":
    main()
