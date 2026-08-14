import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """简单的 2D CNN 声谱图分类模型（经典 CNN 结构）。"""

    def __init__(self,
                 num_class: int,
                 input_size: int,
                 base_channels: int = 32,
                 dropout: float = 0.3):
        super().__init__()

        self.bn0 = nn.BatchNorm2d(1)

        self.block1 = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.fc = nn.Linear(base_channels * 4, num_class)

    def forward(self, x):
        # x: (B, T, F) -> (B, 1, F, T)
        x = x.unsqueeze(1)
        x = x.permute(0, 1, 3, 2)  # (B, 1, F, T)
        x = self.bn0(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


