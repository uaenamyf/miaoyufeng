#!/usr/bin/env python3
"""
only_12_known_raw — 5-Fold CV: CE vs EOS 从头训练
===================================================
场景: 12 个原始个体为已知类, ns-2 和 zwy-5 都作为未知个体.
已知类 labels 0-11, 不包含 ns-2 和 zwy-5.
PAM 使用原始(不降噪)数据.
"""
import os, sys, json, argparse, time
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
from openset_mixed_experiment import (
    set_seed, choose_threshold_by_known_tpr, compute_fpr95,
    safe_auc, safe_aupr, score_by_method,
    build_known_prediction,
)
from sklearn.metrics import accuracy_score
from experiments.eos_core.eos_loss import EOSLoss, compute_eos_accuracy

# ═══════════════ CONFIG ═══════════════
CFG_PATH = "configs/resnet_50_SE_ECA_12class.yml"
OUT_BASE = "experiments/only_12_known_raw"

NUM_KNOWN = 12          # 12 个原始个体, labels 0-11
N_FOLDS = 5
SEED = 42
BS = 32
EPOCHS = 25
LR = 1e-3
WD = 1e-4
EOS_W = 1.0
EOS_NEG = 16
TARGET_TPR = 0.95
ETEMP = 1.0
METHODS = ["msp", "entropy", "energy"]
# ═══════════════════════════════════════


def softmax_np(logits):
    x = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def mk_loader(path, af, cf, mode='train', max_duration=3):
    """Create DataLoader with memory preloading."""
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

    return DataLoader(
        dataset=MemDS(), collate_fn=collate_fn, batch_size=BS,
        shuffle=(mode == 'train'), drop_last=(mode == 'train'), num_workers=0
    )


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


def train_ce(model, dev, train_loader, val_loader):
    """Train with standard cross-entropy (12 known classes)."""
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_acc = 0.0
    best_state = None

    for ep in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for feat, label, _ in train_loader:
            feat, label = feat.to(dev), label.to(dev).long()
            logits = model(feat)
            loss = criterion(logits, label)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            correct += (logits.argmax(1) == label).sum().item()
            total += label.size(0)
        sch.step()

        val_acc = evaluate_closed(model, val_loader, dev)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (ep + 1) % 5 == 0:
            print(f"  [CE] E{ep+1:2d}/{EPOCHS} loss={total_loss/max(total,1):.3f} "
                  f"tra_acc={correct/max(total,1):.3f} val_acc={val_acc:.3f}")

    model.load_state_dict(best_state)
    return best_acc


def train_eos(model, dev, known_loader, neg_loader, val_loader):
    """Train with EOS loss (12 known + PAM noise negatives)."""
    eos = EOSLoss(num_known=NUM_KNOWN, unknown_weight=EOS_W)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_acc = 0.0
    best_state = None
    neg_iter = iter(neg_loader)

    for ep in range(EPOCHS):
        model.train()
        total_loss, known_acc_sum, unif_sum, n_batches = 0.0, 0.0, 0.0, 0
        for kf, kl, _ in known_loader:
            try:
                nf, _, _ = next(neg_iter)
            except StopIteration:
                neg_iter = iter(neg_loader)
                nf, _, _ = next(neg_iter)

            kf, kl = kf.to(dev), kl.to(dev).long()
            nf = nf[:EOS_NEG].to(dev)
            # Pad negative features along time dim to match known features
            if nf.size(1) != kf.size(1):
                pad_len = kf.size(1) - nf.size(1)
                nf = torch.nn.functional.pad(nf, (0, 0, 0, pad_len))
            nl = torch.full((nf.size(0),), NUM_KNOWN, device=dev).long()

            all_feat = torch.cat([kf, nf], 0)
            all_label = torch.cat([kl, nl], 0)
            logits = model(all_feat)
            loss = eos(logits, all_label)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            stats = compute_eos_accuracy(logits, all_label, NUM_KNOWN)
            known_acc_sum += stats.get('known_acc', 0)
            unif_sum += stats.get('unknown_uniformity', 0)
            n_batches += 1

        sch.step()
        val_acc = evaluate_closed(model, val_loader, dev)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (ep + 1) % 5 == 0:
            print(f"  [EOS] E{ep+1:2d}/{EPOCHS} loss={total_loss/max(n_batches,1):.3f} "
                  f"ka={known_acc_sum/max(n_batches,1):.3f} "
                  f"uf={unif_sum/max(n_batches,1):.3f} val_acc={val_acc:.3f}")

    model.load_state_dict(best_state)
    return best_acc


def evaluate_closed(model, loader, dev):
    """Closed-set accuracy."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for feat, label, _ in loader:
            logits = model(feat.to(dev))
            correct += (logits.argmax(1).cpu() == label).sum().item()
            total += label.size(0)
    return correct / max(total, 1)


def infer(model, dev, path, cf, af):
    """Run inference on a list file, return (logits, labels)."""
    loader = mk_loader(path, af, cf, 'eval')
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
    """Compute OSCR (Open Set Classification Rate)."""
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
                 methods, energy_temp, target_tpr,
                 n_unknown_manual=0, n_unknown_pam=0):
    """Full OOD evaluation."""
    known_pred = build_known_prediction(known_logits, known_label_ids)
    known_correct = (known_pred == known_labels)
    closed_acc = float(accuracy_score(known_labels, known_pred))

    results = {}
    for method in methods:
        val_scores = score_by_method(method, val_logits, energy_temp, None, None)
        known_scores = score_by_method(method, known_logits, energy_temp, None, None)
        unknown_scores = score_by_method(method, unknown_logits, energy_temp, None, None)

        if val_scores is None or known_scores is None or unknown_scores is None:
            results[method] = {"error": "score computation failed"}
            continue

        threshold = choose_threshold_by_known_tpr(val_scores, target_tpr)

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

        # Per-type breakdown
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
            by_type[type_name] = {
                "count": end - start,
                "reject_rate": float(np.mean(usub < threshold)),
                "AUROC": safe_auc(yr, sr),
                "FPR95": compute_fpr95(yr, sr),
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


def run_cv(fold=None, device_id=0, model='all'):
    """Run 5-fold CV. If fold is not None, runs only that fold.
    model: 'ce' | 'eos' | 'all'  — which model(s) to train+evaluate.
    """
    print(f"\n{'='*60}")
    print(f"  only_12_known_raw — 5-Fold CV ({model})")
    if fold is not None:
        print(f"  Running fold {fold} only")
    print(f"{'='*60}")

    dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    out_dir = OUT_BASE
    all_fold_results = []

    folds_to_run = [fold] if fold is not None else range(N_FOLDS)

    for fi in folds_to_run:
        print(f"\n{'─'*50}")
        print(f"  Fold {fi}/{N_FOLDS-1}")
        print(f"{'─'*50}")

        fold_dir = os.path.join(out_dir, f"fold_{fi}")
        lists_dir = os.path.join(fold_dir, "lists")
        models_dir = os.path.join(fold_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        set_seed(SEED + fi)
        model_ce, cf, af = mk_model(dev) if model in ('ce', 'all') else (None, None, None)
        model_eos, _, _ = mk_model(dev) if model in ('eos', 'all') else (None, None, None)

        # ── Load data (shared) ──
        train_loader = mk_loader(os.path.join(lists_dir, "known_train.txt"), af, cf, 'train') if cf is not None else None
        val_loader = mk_loader(os.path.join(lists_dir, "known_val.txt"), af, cf, 'eval') if cf is not None else None
        test_loader = mk_loader(os.path.join(lists_dir, "known_test.txt"), af, cf, 'eval') if cf is not None else None
        neg_loader = mk_loader(os.path.join(lists_dir, "pam_noise_negatives.txt"), af, cf, 'train') if cf is not None else None

        # EOS 需要自己的 data loader (独立模型)
        if model in ('eos', 'all'):
            ce_val_acc = 0.0
            eos_val_acc = 0.0
        else:
            ce_val_acc = 0.0
            eos_val_acc = 0.0

        # ── Train CE ──
        if model in ('ce', 'all'):
            print(f"\n  [CE] Training ...")
            t0 = time.time()
            ce_val_acc = train_ce(model_ce, dev, train_loader, val_loader)
            torch.save(model_ce.state_dict(), os.path.join(models_dir, "ce_model.pth"))
            print(f"  [CE] Best val acc: {ce_val_acc:.4f} ({time.time()-t0:.1f}s)")

        # ── Train EOS ──
        if model in ('eos', 'all'):
            # EOS 需要独立的 data loader (用同一套 cf/af)
            if model == 'eos' and cf is None:
                # 重新创建模型和特征器
                model_eos, cf, af = mk_model(dev)
                train_loader = mk_loader(os.path.join(lists_dir, "known_train.txt"), af, cf, 'train')
                val_loader = mk_loader(os.path.join(lists_dir, "known_val.txt"), af, cf, 'eval')
                test_loader = mk_loader(os.path.join(lists_dir, "known_test.txt"), af, cf, 'eval')
                neg_loader = mk_loader(os.path.join(lists_dir, "pam_noise_negatives.txt"), af, cf, 'train')
            print(f"\n  [EOS] Training ...")
            t0 = time.time()
            eos_val_acc = train_eos(model_eos, dev, train_loader, neg_loader, val_loader)
            torch.save(model_eos.state_dict(), os.path.join(models_dir, "eos_model.pth"))
            print(f"  [EOS] Best val acc: {eos_val_acc:.4f} ({time.time()-t0:.1f}s)")

        # ── Evaluate ──
        known_label_ids = list(range(NUM_KNOWN))

        unknown_manual_items = []
        unknown_pam_items = []
        with open(os.path.join(lists_dir, "unknown_manual.txt")) as f:
            unknown_manual_items = [l.strip() for l in f if l.strip()]
        with open(os.path.join(lists_dir, "unknown_pam.txt")) as f:
            unknown_pam_items = [l.strip() for l in f if l.strip()]

        n_manual = len(unknown_manual_items)
        n_pam = len(unknown_pam_items)

        models_to_eval = []
        if model in ('ce', 'all') and model_ce is not None:
            models_to_eval.append((model_ce, "CE"))
        if model in ('eos', 'all') and model_eos is not None:
            models_to_eval.append((model_eos, "EOS"))

        for eval_model, model_name in models_to_eval:
            print(f"\n  [{model_name}] Evaluating ...")

            val_logits, val_labels = infer(eval_model, dev, os.path.join(lists_dir, "known_val.txt"), cf, af)
            test_logits, test_labels = infer(eval_model, dev, os.path.join(lists_dir, "known_test.txt"), cf, af)

            all_unknown_path = os.path.join(lists_dir, "unknown_mix.txt")
            unk_logits, unk_labels = infer(eval_model, dev, all_unknown_path, cf, af)

            eval_results = evaluate_ood(
                test_logits, test_labels,
                val_logits, val_labels,
                unk_logits, unk_labels,
                known_label_ids,
                METHODS, ETEMP, TARGET_TPR,
                n_unknown_manual=n_manual,
                n_unknown_pam=n_pam,
            )

            fold_result = {
                "fold": fi,
                "model": model_name,
                "ce_val_acc": ce_val_acc,
                "eos_val_acc": eos_val_acc,
                "eval": eval_results,
            }

            result_path = os.path.join(fold_dir, f"results_{model_name.lower()}.json")
            with open(result_path, 'w') as f:
                json.dump(fold_result, f, indent=2, ensure_ascii=False, default=str)

            all_fold_results.append(fold_result)

            print(f"  [{model_name}] Fold {fi} summary:")
            for method in METHODS:
                if method in eval_results:
                    r = eval_results[method]
                    if "error" in r:
                        continue
                    print(f"    {method:>8}: AUROC={r['AUROC']:.4f} FPR95={r['FPR95']:.4f} "
                          f"URR={r['unknown_reject_rate']:.4f} KRR={r['known_reject_rate']:.4f}")

    # ── Aggregate (only if all folds are done) ──
    if fold is None and len(all_fold_results) == N_FOLDS * 2:
        print(f"\n{'='*60}")
        print(f"  五折汇总")
        print(f"{'='*60}")
        aggregate_results(all_fold_results, target_tpr=TARGET_TPR)

    return all_fold_results


def aggregate_results(all_fold_results, target_tpr=None):
    """Aggregate fold results and save summary."""
    from collections import defaultdict

    agg = defaultdict(lambda: defaultdict(list))
    for fr in all_fold_results:
        model_name = fr["model"]
        for method, metrics in fr.get("eval", {}).items():
            if "error" in metrics:
                continue
            for key in ["AUROC", "FPR95", "known_reject_rate", "unknown_reject_rate",
                        "known_acc_closed", "known_acc_with_reject"]:
                if key in metrics:
                    agg[model_name][f"{method}_{key}"].append(metrics[key])

            for type_name, type_data in metrics.get("by_type", {}).items():
                for key in ["AUROC", "FPR95", "reject_rate"]:
                    if key in type_data:
                        agg[model_name][f"{method}_{type_name}_{key}"].append(type_data[key])

    tpr_suffix = f"_tpr{target_tpr:.2f}" if target_tpr is not None else ""
    summary = {"scenario": "only_12_known_raw", "n_folds": N_FOLDS, "results": {}}
    if target_tpr is not None:
        summary["target_tpr"] = target_tpr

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

    # Print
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

    summary_path = os.path.join(OUT_BASE, f"summary{tpr_suffix}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  ✅ 汇总保存: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="only_12_known_raw: 5-Fold CV")
    parser.add_argument('--fold', type=int, default=None,
                        help='Specific fold to run (None = all folds)')
    parser.add_argument('--device', type=int, default=0,
                        help='CUDA device ID')
    args = parser.parse_args()

    result = run_cv(fold=args.fold, device_id=args.device)


if __name__ == '__main__':
    main()