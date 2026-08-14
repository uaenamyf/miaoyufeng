#!/usr/bin/env python3
"""
only_12_known_raw — 5-fold 阈值敏感性聚合
输出格式参考 eos_core 的参考表格:
  Method × Loss × TPR × AUROC(%) / OSCRproxy@TPR(%) / Known rejection rate(%) /
  Unknown rejection rate(%) / Known acc with reject(%)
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
# 表格展示顺序: 参考表格为 MSP / Entropy / Energy
DISPLAY_METHODS = ["msp", "entropy", "energy"]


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


def aggregate_all(all_data):
    results = {"by_model": {}}
    for model in MODELS:
        results["by_model"][model] = {}
        for method in METHODS:
            results["by_model"][model][method] = {}
            for tpr in TPRS:
                tpr_key = f"tpr_{tpr:.2f}"
                mv = defaultdict(list)
                for fold, data in all_data.items():
                    if model not in data["models"] or method not in data["models"][model]:
                        continue
                    if tpr_key not in data["models"][model][method]:
                        continue
                    m = data["models"][model][method][tpr_key]
                    mv["known_reject_rate"].append(m["known_reject_rate"])
                    mv["unknown_reject_rate"].append(m["unknown_reject_rate"])
                    mv["known_acc_closed"].append(m["known_acc_closed"])
                    mv["known_acc_with_reject"].append(m["known_acc_with_reject"])
                    mv["AUROC"].append(m["AUROC"])
                    mv["FPR95"].append(m["FPR95"])
                    mv["OSCR_proxy"].append(m["OSCR_proxy"])
                    for tn in m["by_type"]:
                        mv[f"{tn}_unknown_reject_rate"].append(m["by_type"][tn]["unknown_reject_rate"])
                        if tn != "overall" and "AUROC" in m["by_type"][tn]:
                            mv[f"{tn}_AUROC"].append(m["by_type"][tn]["AUROC"])
                        if tn != "overall" and "OSCR_proxy" in m["by_type"][tn]:
                            mv[f"{tn}_OSCR_proxy"].append(m["by_type"][tn]["OSCR_proxy"])
                stats = {k: compute_stats(v) for k, v in mv.items() if v}
                results["by_model"][model][method][tpr_key] = stats
    return results


def pct(v):
    """0.7982 -> 79.8"""
    return v * 100.0


def print_reference_table(results):
    """打印与参考表格一致的汇总表 (5-fold Mean ± Std)"""
    print("\n" + "=" * 140)
    print("  Threshold Sensitivity Analysis - 5-Fold Summary (Mean ± Std)  [unknown = manual + pam_raw]")
    print("=" * 140)

    for model in ["CE", "EOS"]:
        ml = model.lower()
        print(f"\n{'─'*140}")
        print(f"  {model} Model")
        print(f"{'─'*140}")
        hdr = (f"  {'Method':<10} {'TPR':<6} {'AUROC(%)':<16} {'OSCRproxy@TPR(%)':<20} "
               f"{'Known rejection rate(%)':<24} {'Unknown rejection rate(%)':<26} "
               f"{'Known acc with reject(%)':<26}")
        print(hdr)
        print("  " + "-" * 132)

        for method in DISPLAY_METHODS:
            for tpr in TPRS:
                tpr_key = f"tpr_{tpr:.2f}"
                if method not in results["by_model"][ml] or tpr_key not in results["by_model"][ml][method]:
                    continue
                s = results["by_model"][ml][method][tpr_key]
                print(f"  {method:<10} {tpr:<6.2f} "
                      f"{pct(s['AUROC']['mean']):.1f}±{pct(s['AUROC']['std']):.1f}   "
                      f"{pct(s['OSCR_proxy']['mean']):.1f}±{pct(s['OSCR_proxy']['std']):.1f}   "
                      f"{pct(s['known_reject_rate']['mean']):.1f}±{pct(s['known_reject_rate']['std']):.1f}   "
                      f"{pct(s['unknown_reject_rate']['mean']):.1f}±{pct(s['unknown_reject_rate']['std']):.1f}   "
                      f"{pct(s['known_acc_with_reject']['mean']):.1f}±{pct(s['known_acc_with_reject']['std']):.1f}")
            print("  " + "-" * 132)

    # 保存 markdown
    lines = ["# Threshold Sensitivity Analysis - 5-Fold Summary (Mean ± Std)", ""]
    lines.append("> unknown 集合: unknown_mix.txt (manual[ns-2+zwy-5] + pam_raw)，不含 pam_noise_800")
    lines.append("")
    for model in ["CE", "EOS"]:
        ml = model.lower()
        lines.extend([
            f"## {model} Model",
            "",
            "| Method | TPR | AUROC(%) | OSCRproxy@TPR(%) | Known rejection rate(%) | Unknown rejection rate(%) | Known acc with reject(%) |",
            "|:------:|:---:|:--------:|:----------------:|:-----------------------:|:------------------------:|:------------------------:|",
        ])
        for method in DISPLAY_METHODS:
            for tpr in TPRS:
                tpr_key = f"tpr_{tpr:.2f}"
                if method not in results["by_model"][ml] or tpr_key not in results["by_model"][ml][method]:
                    continue
                s = results["by_model"][ml][method][tpr_key]
                line = (f"| {method.upper()} | {tpr:.2f} | "
                        f"{pct(s['AUROC']['mean']):.1f}±{pct(s['AUROC']['std']):.1f} | "
                        f"{pct(s['OSCR_proxy']['mean']):.1f}±{pct(s['OSCR_proxy']['std']):.1f} | "
                        f"{pct(s['known_reject_rate']['mean']):.1f}±{pct(s['known_reject_rate']['std']):.1f} | "
                        f"{pct(s['unknown_reject_rate']['mean']):.1f}±{pct(s['unknown_reject_rate']['std']):.1f} | "
                        f"{pct(s['known_acc_with_reject']['mean']):.1f}±{pct(s['known_acc_with_reject']['std']):.1f} |")
                lines.append(line)
        lines.append("")

    # 分类型表 (manual / pam_raw)
    lines.extend(["## Unknown Rejection Rate by Type", ""])
    for model in ["CE", "EOS"]:
        ml = model.lower()
        lines.extend([f"### {model} Model", ""])
        lines.append("| Method | TPR | manual(ns-2+zwy-5) | pam_raw | overall |")
        lines.append("|:------:|:---:|:------------------:|:-------:|:-------:|")
        for method in DISPLAY_METHODS:
            for tpr in TPRS:
                tpr_key = f"tpr_{tpr:.2f}"
                if method not in results["by_model"][ml] or tpr_key not in results["by_model"][ml][method]:
                    continue
                s = results["by_model"][ml][method][tpr_key]
                manual_rej = s.get("manual_unknown_reject_rate")
                pam_rej = s.get("pam_unknown_reject_rate")
                overall_rej = s.get("overall_unknown_reject_rate", s.get("unknown_reject_rate"))
                if manual_rej and pam_rej and overall_rej:
                    lines.append(
                        f"| {method.upper()} | {tpr:.2f} | "
                        f"{pct(manual_rej['mean']):.1f}±{pct(manual_rej['std']):.1f} | "
                        f"{pct(pam_rej['mean']):.1f}±{pct(pam_rej['std']):.1f} | "
                        f"{pct(overall_rej['mean']):.1f}±{pct(overall_rej['std']):.1f} |")
        lines.append("")

    md_path = os.path.join(OUT_BASE, "SUMMARY_threshold_sweep.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n  ✓ Markdown 已保存: {md_path}")


def main():
    all_data = load_all_results()
    results = aggregate_all(all_data)
    print_reference_table(results)


if __name__ == "__main__":
    main()
