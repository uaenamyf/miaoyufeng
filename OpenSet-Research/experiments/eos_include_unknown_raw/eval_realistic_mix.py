#!/usr/bin/env python3
"""
Include-Unknown-RAW Realistic Mix Evaluation
==============================================
使用原始(不降噪)PAM数据替代降噪版进行Realistic Mix评估。
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import torch, yaml
from torch.utils.data import DataLoader

from macls.data_utils.collate_fn import collate_fn
from macls.data_utils.featurizer import AudioFeaturizer
from macls.data_utils.reader import MAClsDataset
from macls.models import build_model
from macls.utils.utils import dict_to_object

# ═══════════════ CONFIG ═══════════════
CFG_PATH = "configs/resnet_50_SE_ECA_12class.yml"
OUT_BASE = "experiments/eos_include_unknown_raw"
SCENARIOS = ["include_ns2_raw", "include_zwy5_raw"]
NUM_KNOWN = 13
N_FOLDS = 5
BS = 32
TPR_TARGETS = [0.95, 0.90, 0.85, 0.80]
# ═══════════════════════════════════════


def softmax_np(logits):
    x = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def compute_score(method, logits):
    if method == "msp":
        return np.max(softmax_np(logits), axis=1)
    elif method == "entropy":
        probs = softmax_np(logits)
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
        return -entropy
    elif method == "energy":
        return np.log(np.sum(np.exp(logits), axis=1))
    else:
        raise ValueError(f"Unknown method: {method}")


def mk_model(dev):
    with open(CFG_PATH) as f:
        cf = dict_to_object(yaml.load(f.read(), Loader=yaml.FullLoader))
    cf.model_conf.model_args.num_class = NUM_KNOWN
    af = AudioFeaturizer(
        feature_method=cf.preprocess_conf.feature_method,
        use_hf_model=cf.preprocess_conf.get('use_hf_model', False),
        method_args=cf.preprocess_conf.get('method_args', {}),
    )
    m = build_model(input_size=af.feature_dim, configs=cf)
    m.to(dev)
    return m, cf, af


def mk_loader(path, af, cf):
    ds = MAClsDataset(
        data_list_path=path, audio_featurizer=af,
        mode='eval', **cf.dataset_conf.get('dataset', {})
    )
    return DataLoader(
        dataset=ds, collate_fn=collate_fn, batch_size=BS,
        shuffle=False, drop_last=False, num_workers=4
    )


def infer(model, dev, path, cf, af):
    loader = mk_loader(path, af, cf)
    logits, labels = [], []
    model.eval()
    with torch.no_grad():
        for feat, label, _ in loader:
            logits.append(model(feat.to(dev)).cpu().numpy())
            labels.append(label.numpy())
    return (np.concatenate(logits, 0) if logits else np.zeros((0, 0)),
            np.concatenate(labels, 0) if labels else np.zeros((0,)))


def load_ood_with_types(ood_path):
    """Load OOD file with type labels."""
    paths, labels, types = [], [], []
    with open(ood_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            paths.append(parts[0])
            labels.append(int(parts[1]) if len(parts) > 1 else -1)
            types.append(parts[2] if len(parts) > 2 else "unknown")
    return paths, np.array(labels, dtype=np.int64), types


def infer_ood_with_types(model, dev, ood_path, cf, af):
    """Infer OOD data and preserve type labels."""
    paths, labels, types = load_ood_with_types(ood_path)

    tmp_list = ood_path + ".tmp_eval"
    try:
        with open(tmp_list, 'w') as f:
            for p, lb in zip(paths, labels):
                f.write(f"{p}\t{lb}\n")

        logits, lbls = infer(model, dev, tmp_list, cf, af)
        return logits, lbls, types
    finally:
        if os.path.exists(tmp_list):
            os.remove(tmp_list)


def auroc(known_scores, unknown_scores):
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([np.zeros(len(known_scores)), np.ones(len(unknown_scores))])
    s = np.concatenate([-known_scores, -unknown_scores])
    return float(roc_auc_score(y, s))


def threshold_at_tpr(val_scores, target_tpr):
    return float(np.quantile(val_scores, 1.0 - target_tpr))


def evaluate_fold(model, model_name, fi, scenario, device_id, cf, af):
    """Evaluate one fold for realistic mix."""
    fold_dir = os.path.join(OUT_BASE, scenario, f"fold_{fi}")
    list_dir = os.path.join(fold_dir, "lists")
    eval_dir = os.path.join(fold_dir, f"eval_realistic_mix_{model_name.lower()}")
    os.makedirs(eval_dir, exist_ok=True)

    # ── Inference ──
    print(f"  [{model_name}] Fold {fi}: Inferring known_val ...")
    kv_logits, kv_labels = infer(model, device_id, os.path.join(list_dir, "known_val.txt"), cf, af)

    print(f"  [{model_name}] Fold {fi}: Inferring known_test ...")
    kt_logits, kt_labels = infer(model, device_id, os.path.join(list_dir, "known_test.txt"), cf, af)

    # Check if realistic_mix exists
    realistic_mix_path = os.path.join(list_dir, "unknown_mix_realistic.txt")
    if not os.path.exists(realistic_mix_path):
        print(f"  [!] realistic_mix not found: {realistic_mix_path}")
        u_logits, u_labels, u_types = None, None, None
    else:
        print(f"  [{model_name}] Fold {fi}: Inferring realistic_mix ...")
        u_logits, u_labels, u_types = infer_ood_with_types(
            model, device_id, realistic_mix_path, cf, af
        )

    # ── Known metrics ──
    kt_pred = kt_logits.argmax(1)
    kt_correct = (kt_pred == kt_labels)
    closed_acc = float(np.mean(kt_correct))

    # ── Validation scores (for threshold calibration) ──
    kv_scores = {}
    for method in ["msp", "entropy", "energy"]:
        kv_scores[method] = compute_score(method, kv_logits)

    # ── Test known scores ──
    kt_scores = {}
    for method in ["msp", "entropy", "energy"]:
        kt_scores[method] = compute_score(method, kt_logits)

    # ── OOD scores ──
    u_scores = {}
    u_type_indices = {}
    if u_logits is not None:
        for method in ["msp", "entropy", "energy"]:
            u_scores[method] = compute_score(method, u_logits)
        for t in set(u_types):
            u_type_indices[t] = [i for i, tt in enumerate(u_types) if tt == t]

    # ── Evaluate ──
    results = {}
    for method in ["msp", "entropy", "energy"]:
        if u_logits is None:
            results[method] = {"error": "no OOD data"}
            continue

        method_results = {}

        # AUROC (overall)
        overall_auc = auroc(kt_scores[method], u_scores[method])
        method_results["AUROC"] = round(overall_auc, 6)

        # Type-specific AUROC
        type_aurocs = {}
        for t, idx in sorted(u_type_indices.items()):
            type_aurocs[t] = auroc(kt_scores[method], u_scores[method][idx])
        # Add mix (manual + raw pam, excluding pam_noise)
        if 'unknown_manual' in u_type_indices and 'unknown_pam' in u_type_indices:
            mix_idx = u_type_indices['unknown_manual'] + u_type_indices['unknown_pam']
            type_aurocs['mix'] = auroc(kt_scores[method], u_scores[method][mix_idx])
        method_results["AUROC_by_type"] = {t: round(auc, 6) for t, auc in type_aurocs.items()}

        # TPR-based evaluation
        method_results["by_tpr"] = {}
        for tpr in TPR_TARGETS:
            thr = threshold_at_tpr(kv_scores[method], tpr)

            # Known
            known_accept = kt_scores[method] >= thr
            actual_tpr = float(np.mean(known_accept))
            ccr = float(np.sum(kt_correct & known_accept) / max(len(kt_scores[method]), 1))
            krr = float(np.mean(kt_scores[method] < thr))

            # Unknown
            unknown_accept = u_scores[method] >= thr
            unknown_reject = ~unknown_accept

            # By type
            by_type = {}
            for t, idx in sorted(u_type_indices.items()):
                t_reject = float(np.mean(unknown_reject[idx]))
                by_type[t] = {
                    "count": len(idx),
                    "rejected": int(np.sum(unknown_reject[idx])),
                    "reject_rate": round(t_reject, 6),
                }

            # Add mix (manual + raw pam, excluding pam_noise)
            if 'unknown_manual' in u_type_indices and 'unknown_pam' in u_type_indices:
                mix_idx = u_type_indices['unknown_manual'] + u_type_indices['unknown_pam']
                mix_reject = float(np.mean(unknown_reject[mix_idx]))
                by_type['mix'] = {
                    "count": len(mix_idx),
                    "rejected": int(np.sum(unknown_reject[mix_idx])),
                    "reject_rate": round(mix_reject, 6),
                }

            # Overall
            overall_reject = float(np.mean(unknown_reject))
            by_type["overall"] = {
                "count": len(u_scores[method]),
                "rejected": int(np.sum(unknown_reject)),
                "reject_rate": round(overall_reject, 6),
            }

            method_results["by_tpr"][f"{tpr:.2f}"] = {
                "threshold": round(float(thr), 6),
                "actual_TPR": round(actual_tpr, 6),
                "CCR": round(ccr, 6),
                "known_reject_rate": round(krr, 6),
                "unknown_reject_rate": round(overall_reject, 6),
                "by_type": by_type,
            }

        results[method] = method_results

    # ── Save ──
    out = {
        "fold": fi,
        "model": model_name,
        "scenario": scenario,
        "closed_acc": round(closed_acc, 6),
        "results": results,
    }
    out_path = os.path.join(eval_dir, "results.json")
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"  [{model_name}] ✅ Fold {fi} results saved: {out_path}")
    return out


def evaluate_scenario(scenario, device_id, model_type="both"):
    """Evaluate all folds for one scenario."""
    print(f"\n{'='*60}")
    print(f"  Realistic Mix Evaluation: {scenario}")
    print(f"{'='*60}")

    dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    _, cf, af = mk_model(dev)

    all_fold_results = []
    for fi in range(N_FOLDS):
        fold_dir = os.path.join(OUT_BASE, scenario, f"fold_{fi}")
        models_dir = os.path.join(fold_dir, "models")

        for mn in ["ce", "eos"]:
            if model_type != "both" and model_type != mn:
                continue

            model_path = os.path.join(models_dir, f"{mn}_model.pth")
            if not os.path.exists(model_path):
                print(f"  [!] Model not found: {model_path}")
                continue

            model, _, _ = mk_model(dev)
            model.load_state_dict(torch.load(model_path, map_location=dev))
            model_name = mn.upper()

            result = evaluate_fold(model, model_name, fi, scenario, dev, cf, af)
            if result:
                all_fold_results.append(result)

    # ── Aggregate ──
    print(f"\n{'='*60}")
    print(f"  {scenario} — Realistic Mix 五折汇总")
    print(f"{'='*60}")

    aggregate_results(scenario, all_fold_results)


def aggregate_results(scenario, all_fold_results):
    """Aggregate and save summary."""
    from collections import defaultdict

    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for fr in all_fold_results:
        mn = fr["model"]
        for method, m_results in fr.get("results", {}).items():
            if "error" in m_results:
                continue
            agg[mn][method]["AUROC"].append(m_results.get("AUROC", 0))

            for type_name, auc in m_results.get("AUROC_by_type", {}).items():
                agg[mn][method][f"AUROC_{type_name}"].append(auc)

            for tpr_key, tpr_data in m_results.get("by_tpr", {}).items():
                for k in ["actual_TPR", "CCR", "known_reject_rate", "unknown_reject_rate"]:
                    agg[mn][method][f"{tpr_key}_{k}"].append(tpr_data.get(k, 0))

                for type_name, type_data in tpr_data.get("by_type", {}).items():
                    for k in ["reject_rate"]:
                        agg[mn][method][f"{tpr_key}_{type_name}_{k}"].append(type_data.get(k, 0))

    def mstd(vals):
        arr = np.array(vals)
        return f"{np.mean(arr):.4f}±{np.std(arr):.4f}"

    summary = {"scenario": scenario, "n_folds": N_FOLDS, "results": {}}
    for mn in sorted(agg.keys()):
        summary["results"][mn] = {}
        print(f"\n  [{mn}]")
        for method in sorted(agg[mn].keys()):
            print(f"    {method}:")
            for key, vals in sorted(agg[mn][method].items()):
                summary["results"][mn][f"{method}_{key}"] = {
                    "mean_std": mstd(vals),
                    "values": [round(v, 6) for v in vals],
                }
                if len(vals) == N_FOLDS:
                    print(f"      {key}: {mstd(vals)}")

    # Save
    summary_path = os.path.join(OUT_BASE, scenario, "summary_realistic_mix.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  ✅ 汇总保存: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Include-Unknown-RAW Realistic Mix Evaluation")
    parser.add_argument('--scenario', type=str, choices=SCENARIOS + ["all"],
                        default="all")
    parser.add_argument('--model', type=str, choices=["ce", "eos", "both"],
                        default="both")
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()

    scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
    for scenario in scenarios:
        evaluate_scenario(scenario, args.device, args.model)


if __name__ == '__main__':
    main()