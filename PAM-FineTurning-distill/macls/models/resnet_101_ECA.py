import torch.nn as nn
import math

# 假设这些 pooling 类已存在
from macls.models.pooling import AttentiveStatisticsPooling, TemporalAveragePooling
from macls.models.pooling import SelfAttentivePooling, TemporalStatisticsPooling


# ====== 新增 ECALayer ======
class ECALayer(nn.Module):
    """Efficient Channel Attention (ECA) Layer"""
    def __init__(self, channel, gamma=2, b=1):
        super(ECALayer, self).__init__()
        t = int(abs(math.log2(channel) / gamma + b / gamma))
        k = t if t % 2 else t + 1  # 确保 k 为奇数
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=k,
            padding=k // 2,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, 1, c)      # [B, 1, C]
        y = self.conv(y)                        # [B, 1, C]
        y = y.view(b, c, 1, 1)                  # [B, C, 1, 1]
        y = self.sigmoid(y)
        return x * y


# ====== 修改 Bottleneck：使用 ECA 替代 SE ======
class ECABottleneck(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, downsample=None, gamma=2, b=1):
        super(ECABottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        
        # 使用 ECA 替代 SE
        self.eca = ECALayer(planes * self.expansion, gamma=gamma, b=b)
        
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.eca(out)  # ← ECA attention

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out


# ====== 主模型：ResNet with ECA ======
class resnet_101_ECA(nn.Module):
    def __init__(self, num_class, input_size, layers=[3, 4, 23, 3], 
                 num_filters=[32, 64, 128, 256], embd_dim=192,
                 pooling_type="ASP", dropout=0.0,
                 eca_gamma=2, eca_b=1):
        super(resnet_101_ECA, self).__init__()
        self.inplanes = num_filters[0]
        self.emb_size = embd_dim
        
        self.conv1 = nn.Conv2d(1, num_filters[0], kernel_size=3, stride=(1, 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_filters[0])
        self.relu = nn.ReLU(inplace=True)

        # 使用 ECABottleneck
        self.layer1 = self._make_layer(ECABottleneck, num_filters[0], layers[0], gamma=eca_gamma, b=eca_b)
        self.layer2 = self._make_layer(ECABottleneck, num_filters[1], layers[1], stride=(2, 2), gamma=eca_gamma, b=eca_b)
        self.layer3 = self._make_layer(ECABottleneck, num_filters[2], layers[2], stride=(2, 2), gamma=eca_gamma, b=eca_b)
        self.layer4 = self._make_layer(ECABottleneck, num_filters[3], layers[3], stride=(2, 2), gamma=eca_gamma, b=eca_b)

        # 注意：cat_channels 计算方式需与特征图高度一致
        # 经过 3 次 stride=2 下采样，高度变为 input_size // 8
        cat_channels = num_filters[3] * ECABottleneck.expansion * (input_size // 8)

        if pooling_type == "ASP":
            self.pooling = AttentiveStatisticsPooling(cat_channels, 128)
            self.bn2 = nn.BatchNorm1d(cat_channels * 2)
            self.linear = nn.Linear(cat_channels * 2, embd_dim)
            self.bn3 = nn.BatchNorm1d(embd_dim)
        elif pooling_type == "SAP":
            self.pooling = SelfAttentivePooling(cat_channels, 128)
            self.bn2 = nn.BatchNorm1d(cat_channels)
            self.linear = nn.Linear(cat_channels, embd_dim)
            self.bn3 = nn.BatchNorm1d(embd_dim)
        elif pooling_type == "TAP":
            self.pooling = TemporalAveragePooling()
            self.bn2 = nn.BatchNorm1d(cat_channels)
            self.linear = nn.Linear(cat_channels, embd_dim)
            self.bn3 = nn.BatchNorm1d(embd_dim)
        elif pooling_type == "TSP":
            self.pooling = TemporalStatisticsPooling()
            self.bn2 = nn.BatchNorm1d(cat_channels * 2)
            self.linear = nn.Linear(cat_channels * 2, embd_dim)
            self.bn3 = nn.BatchNorm1d(embd_dim)
        else:
            raise Exception(f'没有 {pooling_type} 池化层！')

        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.fc = nn.Linear(embd_dim, num_class)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv1d):  # ECA 的 1D 卷积
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='sigmoid')

    def _make_layer(self, block, planes, blocks, stride=1, gamma=2, b=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample, gamma=gamma, b=b)]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, gamma=gamma, b=b))

        return nn.Sequential(*layers)

    def forward(self, x):
        # x: [B, T, F] → [B, F, T] → [B, 1, F, T]
        x = x.transpose(2, 1)
        x = x.unsqueeze(1)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # reshape to [B, C*H, T] for temporal pooling
        x = x.reshape(x.shape[0], -1, x.shape[-1])

        x = self.pooling(x)
        x = self.bn2(x)
        x = self.linear(x)
        x = self.bn3(x)
        out = self.fc(self.dropout(x))
        return out