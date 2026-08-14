#!/usr/bin/env python3
"""
only_12_known_raw — 评估专用脚本
加载已保存的模型 checkpoint，只跑 OOD 评估（支持不同 TPR）
"""
import os, sys, json, argparse
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

import torch, yaml
from sklearn.metrics import accuracy_score

from macls.data_utils.collate_fn import collate_fn
from macls.data_utils.featurizer import AudioFeaturizer
from macls.data_utils.reader import MAClsDataset
from macls.models import build_model
from macls.utils.utils import dict_to_object
from openset_mixed_experiment import (
    set_seed, choose_threshold_by_known_tpr, compute_fpr95,
    safe_auc, safe_aupr, score_by_method,
    build_known_prediction,
)

CFG_PATH = "configs/resnet_50_SE_ECA_12class.yml"
OUT_BASE = "experiments/only_12_known_raw"
NUM_KNOWN = 12
SEED = 42
BS = 32
ETEMP = 1.0
METHODS = ["msp", "entropy", "energy"]
DEFAULT_TPR = 0.95


def mk_model(dev):
    with open(CFG_PATH) as f:
        cf = dict_to_object(yaml.safe_load(f))
    cf.model_conf.model_args.num_class = NUM_KNOWN
    af = AudioFeaturizer(
        feature_method=cf.preprocess_conf.feature_method,
        use_hf_model=cf.preprocess_conf.get('use_hf_model', False),
        method_args=cf.preprocess_conf.get('method_args', {}),
    )
    m = build_model(input_size=af.feature_dim, configs=cf)
    m.to(dev)
    return m, cf, af


def mk_loader(path, af, cf, mode='train', max_duration=3):
    if not os.path.isfile(path):
        return None
    da = cf.dataset_conf.get('dataset', {})
    da = dict(da)
    da['max_duration'] = max_duration
    ds = MAClsDataset(
        data_list_path=path, audio_featurizer=af,
        mode='extract_feature' if mode != 'eval' else 'eval', **da
    )
    print(f"  [mem] loading {len(ds)} samples ...", flush=True)
    all_feats = [ds[i][0] for i in range(len(ds))]
    all_labels = [ds[i][1] for i in range(len(ds))]

    from torch.utils.data import Dataset as _DS
    class MemDS(_DS):
        def __len__(s): return len(all_feats)
        def __getitem__(s, i): return all_feats[i], all_labels[i]

    return torch.utils.data.DataLoader(
        dataset=MemDS(), collate_fn=collate_fn, batch_size=BS,
        shuffle=(mode == 'train'), drop_last=(mode == 'train'), num_workers=0
    )


def infer(model, dev, path, cf, af):
    loader = mk_loader(path, af, cf, 'eval')
    if loader is None:
        return np.zeros((0, 0)), np.zeros((0,))
    all_logits, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for feat, label, _ in loader:
            all_logits.append(model(feat.to(dev)).cpu().numpy())
            all_labels.append(label.numpy())
    logits = np.concatenate(all_logits, 0) if all_logits else np.zeros((0, 0))
    labels = np.concatenate(all_labels, 0) if all_labels else np.zeros((0,))
    return logits, labels


def compute_oscr(known_scores, known_correct, unknown_scores):
    thresholds = np.unique(known_scores)[::-1]
    ccr_vals, fpr_vals = [], []
    n_known = len(known_scores)
    n_unknown = len(unknown_scores)
    for t in thresholds:
        ccr_vals.append(np.sum(known_correct & (known_scores >= t)) / max(n_known, 1))
        fpr_vals.append(np.sum(unknown_scores >= t) / max(n_unknown, 1))
    ccr_vals = np.array(ccr_vals)
    fpr_vals = np.array(fpr_vals)
    idx = np.argsort(fpr_vals)
    au_oscr = float(np.trapezoid(ccr_vals[idx], fpr_vals[idx])) if len(fpr_vals) > 1 else 0.0
    return {"AU_OSCR": round(au_oscr, 6)}


def evaluate_ood(known_logits, known_labels, val_logits, val_labels,
                 unknown_logits, unknown_labels, known_label_ids,
                 n_unknown_manual=0, n_unknown_pam=0, target_tpr=DEFAULT_TPR):
    known_pred = build_known_prediction(known_logits, known_label_ids)
    known_correct = (known_pred == known_labels)
    closed_acc = float(accuracy_score(known_labels, known_pred))

    results = {}
    for method in METHODS:
        val_scores = score_by_method(method, val_logits, ETEMP, None, None)
        known_scores = score_by_method(method, known_logits, ETEMP, None, None)
        unknown_scores = score_by_method(method, unknown_logits, ETEMP, None, None)

        if val_scores is None or known_scores is None or unknown_scores is None:
            results[method] = {"error": "score computation failed"}
            continue

        threshold = choose_threshold_by_known_tpr(val_scores, target_known_tpr=target_tpr)

        known_accept = known_scores >= threshold
        known_reject_rate = float(np.mean(~known_accept))
        known_acc_with_reject = float(np.mean(known_correct & known_accept))

        unknown_reject = unknown_scores < threshold
        unknown_reject_rate = float(np.mean(unknown_reject))

        y_combined = np.concatenate([np.zeros(len(known_scores)), np.ones(len(unknown_scores))])
        s_combined = np.concatenate([-known_scores, -unknown_scores])
        auroc = safe_auc(y_combined, s_combined)
        fpr95 = compute_fpr95(y_combined, s_combined)
        aupr_out = safe_aupr(y_combined, s_combined)
        aupr_in = safe_aupr(1 - y_combined, np.concatenate([known_scores, unknown_scores]))
        oscr = compute_oscr(known_scores, known_correct, unknown_scores)

        by_type = {}
        offset = 0
        categories = []
        if n_unknown_manual > 0:
            categories.append(('manual', offset, offset + n_unknown_manual))
            offset += n_unknown_manual
        if n_unknown_pam > 0:
            categories.append(('pam', offset, offset + n_unknown_pam))
            offset += n_unknown_pam
        categories.append(('overall', 0, len(unknown_scores)))

        for type_name, start, end in categories:
            usub = unknown_scores[start:end]
            yr = np.concatenate([np.zeros(len(known_scores)), np.ones(len(usub))])
            sr = np.concatenate([-known_scores, -usub])
            oscr_sub = compute_oscr(known_scores, known_correct, usub)
            by_type[type_name] = {
                "count": end - start,
                "reject_rate": float(np.mean(usub < threshold)),
                "AUROC": safe_auc(yr, sr),
                "FPR95": compute_fpr95(yr, sr),
                "OSCR": oscr_sub,
            }

        results[method] = {
            "threshold": float(threshold),
            "known_acc_closed": closed_acc,
            "known_acc_with_reject": known_acc_with_reject,
            "known_reject_rate": known_reject_rate,
            "unknown_reject_rate": unknown_reject_rate,
            "AUROC": auroc,
            "AUPR_out": aupr_out,
            "AUPR_in": aupr_in,
            "FPR95": fpr95,
            "OSCR": oscr,
            "by_type": by_type,
        }

    return results


def eval_fold(fi, device_id, target_tpr=DEFAULT_TPR):
    dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    fold_dir = os.path.join(OUT_BASE, f"fold_{fi}")
    lists_dir = os.path.join(fold_dir, "lists")
    models_dir = os.path.join(fold_dir, "models")

    print(f"\n{'='*60}")
    print(f"  Evaluating fold {fi} (TPR={target_tpr:.2f})")
    print(f"{'='*60}")

    set_seed(SEED + fi)
    model_ce, cf, af = mk_model(dev)
    model_eos, _, _ = mk_model(dev)

    ce_path = os.path.join(models_dir, "ce_model.pth")
    eos_path = os.path.join(models_dir, "eos_model.pth")

    if not os.path.isfile(ce_path):
        print(f"  ❌ CE model not found at {ce_path}")
        return
    model_ce.load_state_dict(torch.load(ce_path, map_location=dev, weights_only=True))
    print(f"  ✅ CE model loaded")

    if not os.path.isfile(eos_path):
        print(f"  ❌ EOS model not found at {eos_path}")
        return
    model_eos.load_state_dict(torch.load(eos_path, map_location=dev, weights_only=True))
    print(f"  ✅ EOS model loaded")

    unknown_manual_items = []
    unknown_pam_items = []
    with open(os.path.join(lists_dir, "unknown_manual.txt")) as f:
        unknown_manual_items = [l.strip() for l in f if l.strip()]
    with open(os.path.join(lists_dir, "unknown_pam.txt")) as f:
        unknown_pam_items = [l.strip() for l in f if l.strip()]
    n_manual = len(unknown_manual_items)
    n_pam = len(unknown_pam_items)

    known_label_ids = list(range(NUM_KNOWN))

    for model, model_name in [(model_ce, "CE"), (model_eos, "EOS")]:
        print(f"\n  [{model_name}] Evaluating ...")

        val_logits, val_labels = infer(model, dev, os.path.join(lists_dir, "known_val.txt"), cf, af)
        test_logits, test_labels = infer(model, dev, os.path.join(lists_dir, "known_test.txt"), cf, af)
        unk_logits, unk_labels = infer(model, dev, os.path.join(lists_dir, "unknown_mix.txt"), cf, af)

        eval_results = evaluate_ood(
            test_logits, test_labels,
            val_logits, val_labels,
            unk_logits, unk_labels,
            known_label_ids,
            n_unknown_manual=n_manual,
            n_unknown_pam=n_pam,
            target_tpr=target_tpr,
        )

        fold_result = {
            "fold": fi,
            "model": model_name,
            "eval": eval_results,
        }

        result_path = os.path.join(fold_dir, f"results_{model_name.lower()}_tpr{target_tpr:.2f}.json")
        with open(result_path, 'w') as f:
            json.dump(fold_result, f, indent=2, ensure_ascii=False, default=str)

        print(f"  [{model_name}] Fold {fi} summary:")
        for method in METHODS:
            if method in eval_results:
                r = eval_results[method]
                if "error" in r:
                    continue
                print(f"    {method:>8}: AUROC={r['AUROC']:.4f} FPR95={r['FPR95']:.4f} "
                      f"URR={r['unknown_reject_rate']:.4f} KRR={r['known_reject_rate']:.4f}")

    return True


def main():
    parser = argparse.ArgumentParser(description="only_12_known_raw: eval-only")
    parser.add_argument('--fold', type=int, required=True, choices=[0, 1, 2, 3, 4])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--tpr', type=float, default=DEFAULT_TPR, help=f'Target TPR (default: {DEFAULT_TPR})')
    args = parser.parse_args()

    success = eval_fold(args.fold, args.device, target_tpr=args.tpr)


if __name__ == '__main__':
    main()