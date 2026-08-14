import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from macls.data_utils.collate_fn import collate_fn
from macls.data_utils.featurizer import AudioFeaturizer
from macls.data_utils.reader import MAClsDataset
from macls.models import build_model
from macls.utils.utils import dict_to_object

# ──────────────────── 所有实验配置写死在这里 ────────────────────
CFG = {
    "configs":          "configs/resnet_50_SE_ECA_12class.yml",
    "model_path":       "models/openset_12class/resnet_50_SE_ECA_MelSpectrogram/best_model/model.pth",
    "train_list":       "dataset/train_list.txt",
    "test_list":        "dataset/test_list.txt",
    "label_list":       "dataset/label_list.txt",                # 完整14类标签（用于实验划分）
    "label_list_12class": "dataset/openset_12class/label_list.txt",  # 12类标签（用于模型构建）
    "unknown_ids":      "5,13",           # 空字符串表示按 --known_count 自动留末尾
    "unknown_names":    "",               # 或用名称指定，如 "ns-2,zwy-5"
    "known_count":      12,
    "val_ratio":        0.1,
    "seed":             42,
    "pam_root":         "dataset/PAM",
    "pam_class_map":    "ns-2_denoised:5,zwy-5_denoised:13",
    "methods":          "msp,entropy,energy,centroid",
    "energy_temp":      1.0,
    "target_known_tpr": 0.95,
    "batch_size":       32,
    "num_workers":      4,
    "max_duration":     None,             # None 表示沿用 eval_conf 配置
    "out_dir":          "output/openset_mixed_run1",
    "use_gpu":          True,
}
# ───────────────────────────────────────────────────────────────


@dataclass
class InferenceOutput:
    logits: np.ndarray
    labels: np.ndarray
    embeddings: Optional[np.ndarray]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_label_names(label_path: str) -> List[str]:
    with open(label_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_list_file(path: str) -> List[Tuple[str, int]]:
    items: List[Tuple[str, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            items.append((parts[0], int(parts[1])))
    return items


def write_list_file(path: str, items: Sequence[Tuple[str, int]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for audio_path, label in items:
            f.write(f"{audio_path}\t{label}\n")


def parse_id_csv(text: str) -> List[int]:
    if not text.strip():
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def resolve_unknown_labels(
    unknown_ids_text: str,
    unknown_names_text: str,
    label_names: Sequence[str],
    known_count: int,
) -> List[int]:
    unknown_ids = parse_id_csv(unknown_ids_text)
    if unknown_ids:
        return sorted(set(unknown_ids))
    if unknown_names_text.strip():
        name_to_id = {name: i for i, name in enumerate(label_names)}
        ids = []
        for name in [x.strip() for x in unknown_names_text.split(",") if x.strip()]:
            if name not in name_to_id:
                raise ValueError(f"未知类名称不存在于label_list中: {name}")
            ids.append(name_to_id[name])
        return sorted(set(ids))

    if known_count >= len(label_names):
        raise ValueError("known_count 必须小于总类别数")
    unknown_num = len(label_names) - known_count
    return list(range(len(label_names) - unknown_num, len(label_names)))


def stratified_split_known_train(
    known_train_pool: Sequence[Tuple[str, int]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    rnd = random.Random(seed)
    by_label: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
    for item in known_train_pool:
        by_label[item[1]].append(item)

    train_items: List[Tuple[str, int]] = []
    val_items: List[Tuple[str, int]] = []
    for label, items in by_label.items():
        items = items[:]
        rnd.shuffle(items)
        if len(items) <= 1:
            train_items.extend(items)
            continue
        n_val = int(round(len(items) * val_ratio))
        n_val = max(1, min(n_val, len(items) - 1))
        val_items.extend(items[:n_val])
        train_items.extend(items[n_val:])

    rnd.shuffle(train_items)
    rnd.shuffle(val_items)
    return train_items, val_items


def collect_pam_unknown_items(pam_root: str, pam_class_map: str) -> List[Tuple[str, int]]:
    if not os.path.isdir(pam_root):
        return []

    mapping: Dict[str, int] = {}
    if pam_class_map.strip():
        for part in pam_class_map.split(","):
            p = part.strip()
            if not p:
                continue
            if ":" not in p:
                raise ValueError(f"pam_class_map 格式错误: {p}")
            d, label = p.split(":", 1)
            mapping[d.strip()] = int(label.strip())

    items: List[Tuple[str, int]] = []
    for dname, mapped_label in mapping.items():
        dpath = os.path.join(pam_root, dname)
        if not os.path.isdir(dpath):
            continue
        for root, _, files in os.walk(dpath):
            for fname in files:
                if fname.endswith(".wav") or fname.endswith(".WAV"):
                    items.append((os.path.join(root, fname).replace("\\", "/"), mapped_label))
    return sorted(items)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def logsumexp_np(x: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def choose_threshold_by_known_tpr(known_scores: np.ndarray, target_known_tpr: float) -> float:
    # knownness 越大越像已知，取分位点保证已知召回率
    quantile = max(0.0, min(1.0, 1.0 - target_known_tpr))
    return float(np.quantile(known_scores, quantile))


def choose_threshold_balanced(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    target_known_tpr: float = 0.90,
    min_unknown_rej: float = 0.50,
) -> float:
    """
    平衡阈值选择: 保证已知召回率 >= target_known_tpr 的前提下，尽可能提高未知拒绝率

    Args:
        known_scores: 验证集已知样本分数
        unknown_scores: 验证集未知样本分数 (可以用ESC-50或pam子集)
        target_known_tpr: 最低可接受的已知样本接受率
        min_unknown_rej: 期望的未知样本最低拒绝率
    """
    # 先找到保证已知TPR的阈值
    quantile = max(0.0, min(1.0, 1.0 - target_known_tpr))
    thresh_tpr = float(np.quantile(known_scores, quantile))

    # 未知样本的实际拒绝率
    actual_unk_rej = np.mean(unknown_scores < thresh_tpr)

    if actual_unk_rej >= min_unknown_rej:
        # 已经满足未知拒绝率，用TPR阈值
        return thresh_tpr
    else:
        # 需要提高阈值来增加未知拒绝率
        # 找到使得未知拒绝率达到 min_unknown_rej 的阈值
        thresh_rej = float(np.quantile(unknown_scores, 1.0 - min_unknown_rej))

        # 取两个阈值中较严格的那个
        final_thresh = max(thresh_tpr, thresh_rej)

        # 计算实际的已知接受率下降
        actual_known_tpr = np.mean(known_scores >= final_thresh)

        print(f"  [阈值调优] TPR阈值={thresh_tpr:.4f} 导致未知拒绝={actual_unk_rej:.2%}")
        print(f"  [阈值调优] 调整后阈值={final_thresh:.4f} 已知接受={actual_known_tpr:.2%} 未知拒绝={np.mean(unknown_scores<final_thresh):.2%}")

        return final_thresh


def choose_threshold_by_youden(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
) -> float:
    """
    用Youden指数选择最优阈值 (Youden's J statistic = sensitivity + specificity - 1)
    在ROC曲线上找距离对角线最远的点

    注意：需要有验证集未知样本才能用！
    """
    from sklearn.metrics import roc_curve

    y_true = np.concatenate([np.zeros(len(known_scores)), np.ones(len(unknown_scores))])
    y_score = np.concatenate([-known_scores, -unknown_scores])  # 负=越已知

    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    # Youden's J = sensitivity + specificity - 1
    #            = TPR + (1-FPR) - 1 = TPR - FPR
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)

    # 注意：thresholds是负的分数，需要转换回来
    best_thresh = -float(thresholds[best_idx])

    actual_known_tpr = np.mean(known_scores >= best_thresh)
    actual_unknown_rej = np.mean(unknown_scores < best_thresh)

    print(f"  [Youden] 最优阈值={best_thresh:.4f} 已知接受={actual_known_tpr:.2%} 未知拒绝={actual_unknown_rej:.2%}")

    return best_thresh


def compute_fpr95(y_unknown: np.ndarray, unknown_scores: np.ndarray) -> float:
    if len(np.unique(y_unknown)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_unknown, unknown_scores)
    idx = np.argmin(np.abs(tpr - 0.95))
    return float(fpr[idx])


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def find_last_linear(model: torch.nn.Module) -> Optional[torch.nn.Linear]:
    last_linear = None
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            last_linear = module
    return last_linear


class OpenSetRunner:
    def __init__(self, configs_path: str, model_path: str, use_gpu: bool, label_list_path: str) -> None:
        with open(configs_path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        self.configs = dict_to_object(raw_cfg)

        if use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        # 自动从标签列表推断 num_class（兼容配置中 num_class=null）
        if self.configs.model_conf.model_args.get("num_class", None) is None:
            with open(label_list_path, "r", encoding="utf-8") as f:
                self.configs.model_conf.model_args.num_class = len([l for l in f if l.strip()])

        self.audio_featurizer = AudioFeaturizer(
            feature_method=self.configs.preprocess_conf.feature_method,
            use_hf_model=self.configs.preprocess_conf.get("use_hf_model", False),
            method_args=self.configs.preprocess_conf.get("method_args", {}),
        )
        self.model = build_model(input_size=self.audio_featurizer.feature_dim, configs=self.configs)
        self.model.to(self.device)

        state = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state)
        self.model.eval()

    def infer_list(
        self,
        list_path: str,
        batch_size: int,
        num_workers: int,
        max_duration: Optional[float] = None,
    ) -> InferenceOutput:
        dataset_args = self.configs.dataset_conf.get("dataset", {})
        dataset_args = dict(dataset_args)
        if max_duration is not None:
            dataset_args["max_duration"] = max_duration
        else:
            eval_conf = self.configs.dataset_conf.get("eval_conf", {})
            if "max_duration" in eval_conf:
                dataset_args["max_duration"] = eval_conf["max_duration"]

        dataset = MAClsDataset(
            data_list_path=list_path,
            audio_featurizer=self.audio_featurizer,
            mode="eval",
            **dataset_args,
        )
        loader = DataLoader(
            dataset=dataset,
            collate_fn=collate_fn,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
        )

        all_logits: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        all_embeddings: List[np.ndarray] = []

        last_linear = find_last_linear(self.model)
        cached: Dict[str, Optional[torch.Tensor]] = {"emb": None}
        hook_handle = None

        if last_linear is not None:
            def _pre_hook(_module, inputs):
                cached["emb"] = inputs[0].detach()

            hook_handle = last_linear.register_forward_pre_hook(_pre_hook)

        with torch.no_grad():
            for features, labels, _ in loader:
                features = features.to(self.device)
                logits = self.model(features)
                all_logits.append(logits.detach().cpu().numpy())
                all_labels.append(labels.numpy())

                if cached["emb"] is not None:
                    emb = cached["emb"]
                    if emb.dim() > 2:
                        emb = emb.reshape(emb.shape[0], -1)
                    all_embeddings.append(emb.detach().cpu().numpy())

        if hook_handle is not None:
            hook_handle.remove()

        logits_np = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 0), dtype=np.float32)
        labels_np = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int64)

        embeddings_np: Optional[np.ndarray] = None
        if all_embeddings:
            embeddings_np = np.concatenate(all_embeddings, axis=0)
            if len(embeddings_np) != len(labels_np):
                embeddings_np = None

        return InferenceOutput(logits=logits_np, labels=labels_np, embeddings=embeddings_np)


def build_known_prediction(logits: np.ndarray, known_label_ids: Sequence[int],
                          model_label_ids: Optional[Sequence[int]] = None) -> np.ndarray:
    """根据已知类标签ID，从logits中获取预测标签。
    
    Args:
        logits: [N, num_model_classes] 模型输出的logits
        known_label_ids: 原始14类标签中的已知类ID列表
        model_label_ids: 模型12类对应的原始标签ID列表（用于模型输出→原始标签映射）
    """
    known_label_ids = sorted(set(known_label_ids))
    if logits.shape[1] < (max(known_label_ids) + 1):
        # 模型输出类别数(12) < 最大原始标签ID(12)，需要做标签映射
        if model_label_ids is not None and len(model_label_ids) == logits.shape[1]:
            # model_label_ids 顺序对应模型输出0..N-1，值为原始标签ID
            idx = np.argmax(logits, axis=1)
            return np.array([model_label_ids[i] for i in idx], dtype=np.int64)
        else:
            return np.argmax(logits, axis=1)
    sub = logits[:, known_label_ids]
    idx = np.argmax(sub, axis=1)
    return np.array([known_label_ids[i] for i in idx], dtype=np.int64)


def score_by_method(
    method: str,
    logits: np.ndarray,
    energy_temp: float,
    embeddings: Optional[np.ndarray],
    centroids: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    probs = softmax_np(logits)

    if method == "msp":
        return np.max(probs, axis=1)
    if method == "entropy":
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
        return -entropy
    if method == "energy":
        return energy_temp * logsumexp_np(logits / energy_temp, axis=1)
    if method == "centroid":
        if embeddings is None or centroids is None or len(centroids) == 0:
            return None
        dists = np.linalg.norm(embeddings[:, None, :] - centroids[None, :, :], axis=2)
        return -np.min(dists, axis=1)
    raise ValueError(f"不支持的方法: {method}")


def build_centroids(embeddings: np.ndarray, labels: np.ndarray, known_label_ids: Sequence[int]) -> np.ndarray:
    feats = []
    for k in sorted(set(known_label_ids)):
        mask = labels == k
        if np.sum(mask) == 0:
            continue
        feats.append(np.mean(embeddings[mask], axis=0))
    if not feats:
        return np.zeros((0, embeddings.shape[1]), dtype=np.float32)
    return np.stack(feats, axis=0)


def evaluate_method(
    method: str,
    known_val_scores: np.ndarray,
    known_test_scores: np.ndarray,
    unknown_scores: np.ndarray,
    known_test_labels: np.ndarray,
    known_test_pred_labels: np.ndarray,
    target_known_tpr: float,
    n_unknown_hand: int = 0,
    n_unknown_pam: int = 0,
) -> Dict:
    threshold = choose_threshold_by_known_tpr(known_val_scores, target_known_tpr)

    known_accept = known_test_scores >= threshold
    unknown_accept = unknown_scores >= threshold
    unknown_reject = ~unknown_accept

    # ---- 已知测试集详细统计 ----
    known_correct_cls = (known_test_pred_labels == known_test_labels)
    known_wrong_cls = ~known_correct_cls

    n_known_total = len(known_test_labels)
    n_correct_accept = int(np.sum(known_correct_cls & known_accept))
    n_correct_reject = int(np.sum(known_correct_cls & ~known_accept))
    n_wrong_accept = int(np.sum(known_wrong_cls & known_accept))
    n_wrong_reject = int(np.sum(known_wrong_cls & ~known_accept))

    # ---- 未知集详细统计 ----
    if n_unknown_hand > 0 and len(unknown_scores) >= (n_unknown_hand + n_unknown_pam):
        hand_accept = unknown_accept[:n_unknown_hand]
        hand_reject = unknown_reject[:n_unknown_hand]
        pam_accept = unknown_accept[n_unknown_hand:n_unknown_hand + n_unknown_pam]
        pam_reject = unknown_reject[n_unknown_hand:n_unknown_hand + n_unknown_pam]
    else:
        hand_accept = unknown_accept
        hand_reject = unknown_reject
        pam_accept = np.array([], dtype=bool)
        pam_reject = np.array([], dtype=bool)

    known_cls_acc_with_reject = float(np.mean((known_correct_cls & known_accept)))

    known_reject_rate = float(np.mean(~known_accept))
    unknown_reject_rate = float(np.mean(unknown_reject))

    y_unknown = np.concatenate(
        [np.zeros_like(known_test_scores, dtype=np.int32), np.ones_like(unknown_scores, dtype=np.int32)]
    )
    unknown_score_all = np.concatenate([-known_test_scores, -unknown_scores])

    auroc_out = safe_auc(y_unknown, unknown_score_all)
    aupr_out = safe_aupr(y_unknown, unknown_score_all)
    y_known = 1 - y_unknown
    knownness_all = np.concatenate([known_test_scores, unknown_scores])
    aupr_in = safe_aupr(y_known, knownness_all)
    fpr95 = compute_fpr95(y_unknown, unknown_score_all)

    known_acc_closed = float(accuracy_score(known_test_labels, known_test_pred_labels))
    known_f1_closed = float(f1_score(known_test_labels, known_test_pred_labels, average="macro"))

    oscr_proxy = float(0.5 * (known_cls_acc_with_reject + unknown_reject_rate))

    details = {
        "known": {
            "total": n_known_total,
            "correct_accept": n_correct_accept,
            "correct_reject": n_correct_reject,
            "wrong_accept": n_wrong_accept,
            "wrong_reject": n_wrong_reject,
        },
        "unknown_hand": {
            "total": int(np.sum(hand_accept) + np.sum(hand_reject)),
            "accept": int(np.sum(hand_accept)),
            "reject": int(np.sum(hand_reject)),
        },
        "unknown_pam": {
            "total": int(np.sum(pam_accept) + np.sum(pam_reject)),
            "accept": int(np.sum(pam_accept)),
            "reject": int(np.sum(pam_reject)),
        },
    }

    return {
        "threshold": float(threshold),
        "known_acc_closed": known_acc_closed,
        "known_f1_closed": known_f1_closed,
        "known_acc_with_reject": known_cls_acc_with_reject,
        "known_reject_rate": known_reject_rate,
        "unknown_reject_rate": unknown_reject_rate,
        "AUROC_out": auroc_out,
        "AUPR_out": aupr_out,
        "AUPR_in": aupr_in,
        "FPR95": fpr95,
        "OSCR_proxy": oscr_proxy,
        "details": details,
    }


def main() -> None:
    cfg = CFG
    set_seed(cfg["seed"])
    os.makedirs(cfg["out_dir"], exist_ok=True)

    label_names = read_label_names(cfg["label_list"])
    total_labels = list(range(len(label_names)))

    unknown_label_ids = resolve_unknown_labels(cfg["unknown_ids"], cfg["unknown_names"], label_names, cfg["known_count"])
    known_label_ids = sorted([x for x in total_labels if x not in set(unknown_label_ids)])

    if len(known_label_ids) != cfg["known_count"]:
        raise ValueError(
            f"已知类数量不匹配: 期望={cfg['known_count']}, 实际={len(known_label_ids)}; unknown_ids={unknown_label_ids}"
        )

    train_items_all = parse_list_file(cfg["train_list"])
    test_items_all = parse_list_file(cfg["test_list"])

    known_train_pool = [x for x in train_items_all if x[1] in set(known_label_ids)]
    known_train, known_val = stratified_split_known_train(known_train_pool, cfg["val_ratio"], cfg["seed"])
    known_test = [x for x in test_items_all if x[1] in set(known_label_ids)]

    unknown_hand = [x for x in (train_items_all + test_items_all) if x[1] in set(unknown_label_ids)]
    pam_unknown = collect_pam_unknown_items(cfg["pam_root"], cfg["pam_class_map"])

    mixed_unknown = unknown_hand + pam_unknown

    split_dir = os.path.join(cfg["out_dir"], "lists")
    known_train_path = os.path.join(split_dir, "known_train.txt")
    known_val_path = os.path.join(split_dir, "known_val.txt")
    known_test_path = os.path.join(split_dir, "known_test.txt")
    unknown_mixed_path = os.path.join(split_dir, "unknown_mixed.txt")

    write_list_file(known_train_path, known_train)
    write_list_file(known_val_path, known_val)
    write_list_file(known_test_path, known_test)
    write_list_file(unknown_mixed_path, mixed_unknown)

    runner = OpenSetRunner(cfg["configs"], cfg["model_path"], cfg["use_gpu"], cfg["label_list_12class"])

    train_out = runner.infer_list(known_train_path, cfg["batch_size"], cfg["num_workers"], cfg["max_duration"])
    val_out = runner.infer_list(known_val_path, cfg["batch_size"], cfg["num_workers"], cfg["max_duration"])
    known_test_out = runner.infer_list(known_test_path, cfg["batch_size"], cfg["num_workers"], cfg["max_duration"])
    unknown_out = runner.infer_list(unknown_mixed_path, cfg["batch_size"], cfg["num_workers"], cfg["max_duration"])

    centroids = None
    if train_out.embeddings is not None and len(train_out.embeddings) > 0:
        centroids = build_centroids(train_out.embeddings, train_out.labels, known_label_ids)

    # 读取12类模型标签映射：模型输出下标 → 原始标签ID
    model_12class_names = read_label_names(cfg["label_list_12class"])
    model_label_ids = [int(name.split('\t')[-1]) if '\t' in name else i for i, name in enumerate(model_12class_names)]

    known_test_pred = build_known_prediction(known_test_out.logits, known_label_ids, model_label_ids)

    methods = [m.strip() for m in cfg["methods"].split(",") if m.strip()]
    results = {}

    for method in methods:
        known_val_scores = score_by_method(
            method, val_out.logits, cfg["energy_temp"], val_out.embeddings, centroids)
        known_test_scores = score_by_method(
            method, known_test_out.logits, cfg["energy_temp"], known_test_out.embeddings, centroids)
        unknown_scores = score_by_method(
            method, unknown_out.logits, cfg["energy_temp"], unknown_out.embeddings, centroids)

        if known_val_scores is None or known_test_scores is None or unknown_scores is None:
            print(f"[WARN] 方法 {method} 无法运行（通常是缺少embedding），已跳过")
            continue

        metrics = evaluate_method(
            method=method,
            known_val_scores=known_val_scores,
            known_test_scores=known_test_scores,
            unknown_scores=unknown_scores,
            known_test_labels=known_test_out.labels,
            known_test_pred_labels=known_test_pred,
            target_known_tpr=cfg["target_known_tpr"],
            n_unknown_hand=len(unknown_hand),
            n_unknown_pam=len(pam_unknown),
        )
        results[method] = metrics

    summary = {
        "config": {
            "unknown_label_ids": unknown_label_ids,
            "unknown_label_names": [label_names[i] for i in unknown_label_ids],
            "known_label_ids": known_label_ids,
            "known_count": len(known_label_ids),
            "samples": {
                "known_train": len(known_train),
                "known_val": len(known_val),
                "known_test": len(known_test),
                "unknown_hand": len(unknown_hand),
                "unknown_pam": len(pam_unknown),
                "unknown_mixed": len(mixed_unknown),
            },
        },
        "results": results,
    }

    out_json = os.path.join(cfg["out_dir"], "metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("混合开集实验完成")
    print(f"输出文件: {out_json}")
    print("实验划分:")
    print(f"  known_train={len(known_train)} known_val={len(known_val)} known_test={len(known_test)}")
    print(f"  unknown_hand={len(unknown_hand)} unknown_pam={len(pam_unknown)} mixed={len(mixed_unknown)}")
    print("-" * 70)
    print(f"闭集基线: Acc={metrics.get(list(results.keys())[0], {}).get('known_acc_closed', 0):.4f}  |  "
          f"F1={metrics.get(list(results.keys())[0], {}).get('known_f1_closed', 0):.4f}")
    print("-" * 70)
    for method, m in results.items():
        d = m["details"]
        k = d["known"]
        uh = d["unknown_hand"]
        up = d["unknown_pam"]
        print(f"\n{'='*60}")
        print(f"  [{method.upper()}]  阈值={m['threshold']:.4f}")
        print(f"{'='*60}")
        print(f"  概览: AUROC={m['AUROC_out']:.4f}  FPR95={m['FPR95']:.4f}  "
              f"拒识后Acc={m['known_acc_with_reject']:.4f}")
        print(f"")
        print(f"  ┌─ 已知测试集 ({k['total']}条) ─────────────────────────────")
        print(f"  │  正确分类+接受: {k['correct_accept']:>5d}  ({k['correct_accept']/k['total']*100:5.1f}%)  ✓ 理想")
        print(f"  │  正确分类+拒绝: {k['correct_reject']:>5d}  ({k['correct_reject']/k['total']*100:5.1f}%)  ⚠ 误拒")
        print(f"  │  错误分类+接受: {k['wrong_accept']:>5d}  ({k['wrong_accept']/k['total']*100:5.1f}%)  ✗ 漏网")
        print(f"  │  错误分类+拒绝: {k['wrong_reject']:>5d}  ({k['wrong_reject']/k['total']*100:5.1f}%)  ✓ 正确拒")
        print(f"  │  已知总拒识率: {m['known_reject_rate']*100:.1f}%")
        print(f"  │")
        print(f"  ├─ 手录未知 ({uh['total']}条) ───────────────────────────────")
        print(f"  │  拒绝: {uh['reject']:>5d}  ({uh['reject']/uh['total']*100:5.1f}%)  ✓ 正确拒识")
        print(f"  │  接受: {uh['accept']:>5d}  ({uh['accept']/uh['total']*100:5.1f}%)  ✗ 漏过")
        print(f"  │")
        print(f"  └─ PAM未知 ({up['total']}条) ────────────────────────────────")
        print(f"     拒绝: {up['reject']:>5d}  ({up['reject']/up['total']*100:5.1f}%)  ✓ 正确拒识")
        print(f"     接受: {up['accept']:>5d}  ({up['accept']/up['total']*100:5.1f}%)  ✗ 漏过")
    print(f"\n{'='*80}")


if __name__ == "__main__":
    main()
