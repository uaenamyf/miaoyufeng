import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """Knowledge distillation loss for teacher-student fine-tuning."""

    def __init__(self, temperature=4.0, reduction='batchmean'):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(self, student_logits, teacher_logits):
        temperature = self.temperature
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        return F.kl_div(student_log_probs, teacher_probs, reduction=self.reduction) * (temperature ** 2)