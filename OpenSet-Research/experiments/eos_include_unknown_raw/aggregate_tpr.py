#!/usr/bin/env python3
"""
聚合 TPR-specific 结果文件 (results_*_tpr*.json) 并生成 summary。
避免 eval_only.py 中聚合时读取非 TPR 后缀文件的 bug。
"""
import os, sys, json
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

OUT_BASE = "experiments/eos_include_unknown_raw"
METHODS = ["msp", "entropy", "energy"]
TPRS = [0.95, 0.90, 0.85, 0.80]


def aggregate_tpr(scenario, target_tpr):
    out_dir = os.path.join(OUT_BASE, scenario)
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))

    for fi in range(5):
        for mn in ["CE", "EOS"]:
            rp = os.path.join(out_dir, f"fold_{fi}", f"results_{mn.lower()}_tpr{target_tpr:.2f}.json")
            if not os.path.isfile(rp):
                print(f"  ⚠️  Missing: {rp}")
                continue
            with open(rp) as f:
                fr = json.load(f)
            for method, metrics in fr.get("eval", {}).items():
                if "error" in metrics:
                    continue
                for key in ["AUROC", "FPR95", "known_reject_rate", "unknown_reject_rate",
                            "known_acc_closed", "known_acc_with_reject"]:
                    if key in metrics:
                        agg[mn][f"{method}_{key}"].append(metrics[key])
                # Capture OSCR (AU_OSCR)
                if "OSCR" in metrics and "AU_OSCR" in metrics["OSCR"]:
                    agg[mn][f"{method}_AU_OSCR"].append(metrics["OSCR"]["AU_OSCR"])
                for type_name, type_data in metrics.get("by_type", {}).items():
                    for key in ["AUROC", "FPR95", "reject_rate"]:
                        if key in type_data:
                            agg[mn][f"{method}_{type_name}_{key}"].append(type_data[key])
                    if "OSCR" in type_data and "AU_OSCR" in type_data["OSCR"]:
                        agg[mn][f"{method}_{type_name}_AU_OSCR"].append(type_data["OSCR"]["AU_OSCR"])

    summary = {
        "scenario": scenario,
        "target_tpr": target_tpr,
        "n_folds": 5,
        "results": {}
    }
    for model_name, metrics in agg.items():
        summary["results"][model_name] = {}
        for key, values in metrics.items():
            mean = float(np.mean(values))
            std = float(np.std(values))
            summary["results"][model_name][key] = {
                "mean": round(mean, 6),
                "std": round(std, 6),
                "values": [round(v, 6) for v in values],
            }

    # Save per-TPR summary
    summary_path = os.path.join(out_dir, f"summary_tpr{target_tpr:.2f}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"  ✅  TPR={target_tpr:.2f} 汇总保存: {summary_path}")

    # Print
    print(f"\n  [{scenario}] TPR={target_tpr:.2f} 聚合 ({len(agg.get('CE',{}).get('msp_AUROC',[]))} folds):")
    for model_name in ["CE", "EOS"]:
        if model_name not in summary["results"]:
            continue
        print(f"\n  [{model_name}]")
        r = summary["results"][model_name]
        for method in METHODS:
            auroc_key = f"{method}_AUROC"
            fpr95_key = f"{method}_FPR95"
            urr_key = f"{method}_unknown_reject_rate"
            krr_key = f"{method}_known_reject_rate"
            parts = []
            if auroc_key in r:
                parts.append(f"AUROC={r[auroc_key]['mean']:.4f}±{r[auroc_key]['std']:.4f}")
            if fpr95_key in r:
                parts.append(f"FPR95={r[fpr95_key]['mean']:.4f}")
            if urr_key in r:
                parts.append(f"URR={r[urr_key]['mean']:.4f}")
            if krr_key in r:
                parts.append(f"KRR={r[krr_key]['mean']:.4f}")
            print(f"    {method:>8}: {'  '.join(parts)}")

            for type_name in ["manual", "pam", "overall"]:
                t_auroc = f"{method}_{type_name}_AUROC"
                t_rej = f"{method}_{type_name}_reject_rate"
                if t_auroc in r:
                    print(f"    {method:>8} [{type_name:>7}]: AUROC={r[t_auroc]['mean']:.4f}±{r[t_auroc]['std']:.4f}  "
                          f"reject_rate={r[t_rej]['mean']:.4f}" if t_rej in r else "")

    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Aggregate TPR-specific results")
    parser.add_argument('--scenario', type=str, required=True, choices=["include_ns2_raw", "include_zwy5_raw"])
    parser.add_argument('--tpr', type=float, default=None, help='TPR to aggregate (default: all)')
    args = parser.parse_args()

    tprs = [args.tpr] if args.tpr is not None else TPRS
    for tpr in tprs:
        aggregate_tpr(args.scenario, tpr)


if __name__ == '__main__':
    main()