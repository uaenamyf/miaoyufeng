#!/usr/bin/env python3
"""
only_12_known_raw — 汇总 TPR 评估结果
从 per-fold 的 results_{ce,eos}_tpr*.json 汇总生成 summary_tpr*.json
"""
import os, sys, json, argparse
import numpy as np
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

OUT_BASE = "experiments/only_12_known_raw"
N_FOLDS = 5
METHODS = ["msp", "entropy", "energy"]
TPRS = [0.95, 0.90, 0.85, 0.80]


def aggregate_tpr(target_tpr):
    """Aggregate all folds for a given TPR."""
    print(f"\n  Aggregating TPR={target_tpr:.2f} ...")

    agg = defaultdict(lambda: defaultdict(list))

    for fi in range(N_FOLDS):
        for model_name in ["CE", "EOS"]:
            rp = os.path.join(OUT_BASE, f"fold_{fi}", f"results_{model_name.lower()}_tpr{target_tpr:.2f}.json")
            if not os.path.isfile(rp):
                # Try without TPR suffix
                rp_alt = os.path.join(OUT_BASE, f"fold_{fi}", f"results_{model_name.lower()}.json")
                if os.path.isfile(rp_alt):
                    rp = rp_alt
                else:
                    print(f"  ⚠️  fold_{fi} {model_name} TPR={target_tpr:.2f} 结果文件缺失")
                    continue

            with open(rp) as f:
                fr = json.load(f)

            for method, metrics in fr.get("eval", {}).items():
                if "error" in metrics:
                    continue
                for key in ["AUROC", "FPR95", "known_reject_rate", "unknown_reject_rate",
                            "known_acc_closed", "known_acc_with_reject"]:
                    if key in metrics:
                        agg[model_name][f"{method}_{key}"].append(metrics[key])

                if "OSCR" in metrics and "AU_OSCR" in metrics["OSCR"]:
                    agg[model_name][f"{method}_AU_OSCR"].append(metrics["OSCR"]["AU_OSCR"])

                for type_name, type_data in metrics.get("by_type", {}).items():
                    for key in ["AUROC", "FPR95", "reject_rate"]:
                        if key in type_data:
                            agg[model_name][f"{method}_{type_name}_{key}"].append(type_data[key])
                    if "OSCR" in type_data and "AU_OSCR" in type_data["OSCR"]:
                        agg[model_name][f"{method}_{type_name}_AU_OSCR"].append(type_data["OSCR"]["AU_OSCR"])

    summary = {"scenario": "only_12_known_raw", "target_tpr": target_tpr, "n_folds": N_FOLDS, "results": {}}
    for model_name, metrics in agg.items():
        summary["results"][model_name] = {}
        for key, values in metrics.items():
            if len(values) != N_FOLDS:
                print(f"  ⚠️  {model_name}.{key}: 只有 {len(values)}/{N_FOLDS} folds")
            mean = float(np.mean(values))
            std = float(np.std(values))
            summary["results"][model_name][key] = {
                "mean": round(mean, 6),
                "std": round(std, 6),
                "values": [round(v, 6) for v in values],
            }

    # Print summary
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
            if auroc_key in r:
                print(f"    {method:>8}: AUROC={r[auroc_key]['mean']:.4f}±{r[auroc_key]['std']:.4f}  "
                      f"FPR95={r.get(fpr95_key,{}).get('mean',0):.4f}  "
                      f"URR={r.get(urr_key,{}).get('mean',0):.4f}  "
                      f"KRR={r.get(krr_key,{}).get('mean',0):.4f}")

            for type_name in ["manual", "pam", "overall"]:
                ta_key = f"{method}_{type_name}_AUROC"
                tr_key = f"{method}_{type_name}_reject_rate"
                if ta_key in r:
                    print(f"    {method:>8} [{type_name:>7}]: AUROC={r[ta_key]['mean']:.4f}±{r[ta_key]['std']:.4f}  "
                          f"reject_rate={r.get(tr_key,{}).get('mean',0):.4f}")

    summary_path = os.path.join(OUT_BASE, f"summary_tpr{target_tpr:.2f}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"  ✅ 汇总保存: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="only_12_known_raw: aggregate TPR results")
    parser.add_argument('--tpr', type=float, nargs='+', default=TPRS,
                        help=f'TPR value(s) to aggregate (default: all)')
    args = parser.parse_args()

    for tpr in args.tpr:
        aggregate_tpr(tpr)


if __name__ == '__main__':
    main()