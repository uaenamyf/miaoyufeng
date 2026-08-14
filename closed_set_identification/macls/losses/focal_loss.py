"""
Focal Loss 用于处理样本不平衡问题
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss: 用于解决类别不平衡问题
    
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    其中：
    - alpha: 平衡因子，可以是一个标量或每个类别的权重
    - gamma: 聚焦参数，gamma越大，对难分类样本的关注越多
    - p_t: 模型预测的置信度
    
    适用于：
    - 样本不平衡的分类任务
    - 难样本挖掘
    """
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean', label_smoothing=0.0):
        """
        Args:
            alpha: 平衡因子，可以是标量或每个类别的权重列表/张量
            gamma: 聚焦参数，默认2.0
            reduction: 'mean', 'sum', 'none'
            label_smoothing: 标签平滑参数
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        """
        Args:
            inputs: 模型输出logits (B, num_classes)
            targets: 真实标签 (B,)
        Returns:
            loss: Focal Loss值
        """
        # AMP下inputs可能是half，统一转float32确保兼容
        inputs = inputs.float()
        # 计算交叉熵
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        
        # 计算p_t (预测概率)
        pt = torch.exp(-ce_loss)  # p_t = exp(-CE_loss)
        
        # 获取alpha权重
        if isinstance(self.alpha, (float, int)):
            alpha_t = self.alpha
        else:
            # 如果是每个类别的权重
            alpha_t = self.alpha[targets]
        
        # 计算Focal Loss
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedFocalLoss(nn.Module):
    """
    加权Focal Loss: 结合类别权重和Focal Loss
    
    适用于：
    - 样本严重不平衡的任务
    - 需要同时考虑类别频率和难易度的任务
    """
    def __init__(self, class_weights=None, alpha=1.0, gamma=2.0, reduction='mean', label_smoothing=0.0):
        """
        Args:
            class_weights: 每个类别的权重，可以是列表、张量或None（自动计算）
            alpha: 额外的平衡因子
            gamma: 聚焦参数
            reduction: 'mean', 'sum', 'none'
            label_smoothing: 标签平滑参数
        """
        super(WeightedFocalLoss, self).__init__()
        self.class_weights = class_weights
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        
        if class_weights is not None:
            if isinstance(class_weights, list):
                self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
            elif isinstance(class_weights, torch.Tensor):
                self.class_weights = class_weights
            else:
                raise ValueError(f"class_weights must be list or tensor, got {type(class_weights)}")
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: 模型输出logits (B, num_classes)
            targets: 真实标签 (B,)
        Returns:
            loss: 加权Focal Loss值
        """
        # AMP下inputs可能是half，但F.cross_entropy的weight不支持half，统一转float32
        inputs = inputs.float()
        
        # 计算交叉熵
        if self.class_weights is not None:
            # 将权重移到正确的设备
            if self.class_weights.device != inputs.device:
                self.class_weights = self.class_weights.to(inputs.device)
            ce_loss = F.cross_entropy(
                inputs, targets, 
                weight=self.class_weights,
                reduction='none',
                label_smoothing=self.label_smoothing
            )
        else:
            ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        
        # 计算p_t
        pt = torch.exp(-ce_loss)
        
        # 获取alpha权重
        if isinstance(self.alpha, (float, int)):
            alpha_t = self.alpha
        else:
            alpha_t = self.alpha[targets]
        
        # 计算Focal Loss
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def compute_class_weights(labels, method='balanced'):
    """
    计算类别权重
    
    Args:
        labels: 标签列表或张量
        method: 'balanced' 或 'inverse_freq'
    
    Returns:
        weights: 类别权重张量
    """
    if isinstance(labels, list):
        labels = torch.tensor(labels)
    
    unique_labels, counts = torch.unique(labels, return_counts=True)
    num_classes = len(unique_labels)
    total_samples = len(labels)
    
    if method == 'balanced':
        # sklearn的balanced方法
        weights = total_samples / (num_classes * counts.float())
    elif method == 'inverse_freq':
        # 逆频率方法
        weights = total_samples / (num_classes * counts.float())
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # 归一化权重
    weights = weights / weights.sum() * num_classes
    
    return weights
