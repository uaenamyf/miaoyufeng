"""
损失函数模块
"""
from .focal_loss import FocalLoss, WeightedFocalLoss
from .distill_loss import DistillationLoss

__all__ = ['FocalLoss', 'WeightedFocalLoss', 'DistillationLoss']
