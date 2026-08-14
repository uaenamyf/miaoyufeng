"""
EOS (Entropic Open-Set) Loss 实现
==================================
参考论文: "Acoustic recognition of individuals in closed and open bird populations"
(Huang et al., 2025, Ecological Informatics)

EOS Loss (Dhamija et al., 2018):
- 已知类样本 (label < num_known): 标准交叉熵 (one-hot target)
- 未知/负类样本 (label == num_known): 均匀分布目标 (1/K for each known class)

直观理解: 当模型看到来自未知类别的输入时, 应对其类别归属保持最大不确定性,
即强制输出在所有已知类上的均匀概率分布, 从而最大化输出熵。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EOSLoss(nn.Module):
    """Entropic Open-Set Loss.

    对已知样本使用标准 CE, 对未知样本使用均匀目标 CE。

    Args:
        num_known: 已知类别数 K
        label_smoothing: 已知类的标签平滑系数 (0.0 表示不使用)
        unknown_weight: 未知样本损失的权重 (相对于已知样本)
    """

    def __init__(self, num_known: int, label_smoothing: float = 0.0,
                 unknown_weight: float = 1.0):
        super().__init__()
        self.num_known = num_known
        self.label_smoothing = label_smoothing
        self.unknown_weight = unknown_weight

        # 预计算均匀分布目标向量: [1/K, 1/K, ..., 1/K]
        uniform_target = torch.full((num_known,), 1.0 / num_known)
        self.register_buffer('uniform_target', uniform_target)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [N, num_known] 模型输出的 logits
            labels: [N] 标签, 已知类为 0..K-1, 未知/负类为 K (即 num_known)
        Returns:
            scalar loss
        """
        device = logits.device

        # 分离已知和未知样本
        known_mask = (labels < self.num_known)
        unknown_mask = (labels == self.num_known)

        loss_known = torch.tensor(0.0, device=device)
        loss_unknown = torch.tensor(0.0, device=device)

        # ── 已知样本: 标准交叉熵 ──
        if known_mask.any():
            known_logits = logits[known_mask]
            known_labels = labels[known_mask]
            loss_known = F.cross_entropy(
                known_logits, known_labels,
                label_smoothing=self.label_smoothing,
            )

        # ── 未知样本: 均匀目标交叉熵 ──
        # CE with uniform target = -sum( (1/K) * log(p_i) ) = log(K) - (1/K)*sum(logit_i) + log(sum(exp(logit_i)))
        # 等价于: -mean(log_softmax) over all classes
        if unknown_mask.any():
            unknown_logits = logits[unknown_mask]
            # 方法: 对每个未知样本, 计算其 softmax 与均匀分布的交叉熵
            # 直接用 log_softmax + uniform target
            log_probs = F.log_softmax(unknown_logits, dim=1)  # [N_u, K]
            # CE = -sum(target * log_prob) = -mean(log_prob) 因为 target 是均匀的
            uniform = self.uniform_target.to(device)  # [K]
            loss_unknown = -(log_probs * uniform.unsqueeze(0)).sum(dim=1).mean()

        # ── 总损失 ──
        total_known = known_mask.sum().item()
        total_unknown = unknown_mask.sum().item()
        total = total_known + total_unknown

        if total == 0:
            return torch.tensor(0.0, device=device)

        # 加权平均
        weight_known = total_known / total if total > 0 else 0.0
        weight_unknown = total_unknown / total * self.unknown_weight if total > 0 else 0.0
        norm = weight_known + weight_unknown
        if norm > 0:
            loss = (weight_known * loss_known + weight_unknown * loss_unknown) / norm
        else:
            loss = loss_known + loss_unknown

        return loss


def compute_eos_accuracy(logits: torch.Tensor, labels: torch.Tensor,
                         num_known: int) -> dict:
    """计算 EOS 训练时的准确率统计。

    Returns:
        dict with:
        - known_acc: 已知样本分类准确率
        - unknown_uniformity: 未知样本输出熵与最大均匀熵的比值 (越接近 1 越好)
    """
    device = logits.device
    known_mask = (labels < num_known)
    unknown_mask = (labels == num_known)

    result = {}

    if known_mask.any():
        known_logits = logits[known_mask]
        known_labels = labels[known_mask]
        pred = known_logits.argmax(dim=1)
        result['known_acc'] = (pred == known_labels).float().mean().item()

    if unknown_mask.any():
        unknown_logits = logits[unknown_mask]
        probs = F.softmax(unknown_logits, dim=1)
        # 计算熵
        entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=1)
        max_entropy = torch.log(torch.tensor(num_known, dtype=torch.float32, device=device))
        result['unknown_uniformity'] = (entropy / max_entropy).mean().item()

    return result
