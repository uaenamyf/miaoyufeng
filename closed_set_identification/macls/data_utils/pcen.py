# -*- coding: utf-8 -*-
"""
PCEN (Per-Channel Energy Normalization) PyTorch 实现
===================================================
PCEN 公式: PCEN(t,f) = (E(t,f) / (eps + (M(t,f))^alpha)^delta - s^delta

其中 E = Mel 能量谱，M = 时间平滑（一阶 IIR），
alpha = 压缩指数，delta = 偏置指数，s = 平滑系数。

参考: "Per-Channel Energy Normalization: Why and How" (Lostanlen et al., 2019)
"""
import torch
import torch.nn as nn
import torchaudio


class PCENTransform(nn.Module):
    """PCEN 频谱变换：STFT → Mel 滤波器组 → PCEN 归一化

    输出形状: (batch, n_mels, time)
    """
    def __init__(self,
                 sample_rate=32000,
                 n_fft=1024,
                 hop_length=320,
                 win_length=None,
                 n_mels=80,
                 f_min=0.0,
                 f_max=None,
                 alpha=0.98,
                 delta=2.0,
                 smooth=0.04,
                 eps=1e-6,
                 trainable=False):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max or (sample_rate // 2)
        self.eps = eps

        # Mel 频谱
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=self.win_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            window_fn=torch.hann_window,
            power=2.0,  # 能量谱
            normalized=False,
        )

        if trainable:
            self.alpha = nn.Parameter(torch.tensor(alpha))
            self.delta = nn.Parameter(torch.tensor(delta))
            self.smooth = nn.Parameter(torch.tensor(smooth))
        else:
            self.register_buffer('alpha', torch.tensor(alpha))
            self.register_buffer('delta', torch.tensor(delta))
            self.register_buffer('smooth', torch.tensor(smooth))

    def forward(self, waveforms):
        """

        Args:
            waveforms: (batch, time) 或 (batch, 1, time)

        Returns:
            features: (batch, n_mels, time) PCEN 归一化后的特征
        """
        if waveforms.dim() == 3:
            waveforms = waveforms.squeeze(1)

        # 1. Mel 能量谱
        # MelSpectrogram 输出: (batch, n_mels, time)
        E = self.mel_spec(waveforms)  # 能量谱（非 log）

        # 2. PCEN
        # 确保参数为正
        alpha = torch.abs(self.alpha)
        delta = torch.abs(self.delta)
        s = torch.abs(self.smooth)

        # 时间平滑：一阶 IIR 滤波器
        # M[t] = (1 - s) * M[t-1] + s * E[t]
        # 使用累积和实现
        batch, n_mels, time = E.shape
        E_t = E.transpose(1, 2)  # (batch, time, n_mels)

        # 逐通道 IIR 平滑
        M = []
        prev = E_t[:, 0, :]  # (batch, n_mels) 用第一帧初始化
        M.append(prev)
        for t in range(1, time):
            prev = (1.0 - s) * prev + s * E_t[:, t, :]
            M.append(prev)
        M = torch.stack(M, dim=1)  # (batch, time, n_mels)
        M = M.transpose(1, 2)  # (batch, n_mels, time)

        # PCEN 公式
        denominator = self.eps + torch.pow(M, alpha) + torch.pow(s, alpha)
        denominator = torch.clamp(denominator, min=self.eps)
        pcen = E / denominator
        pcen = torch.pow(pcen, delta) - torch.pow(s, delta)
        pcen = torch.clamp(pcen, min=0.0)  # 非负

        # 3. 归一化（与现有 MelSpectrogram 一致）
        pcen = pcen - pcen.mean(1, keepdim=True)

        return pcen


class PCENTransformOnline(nn.Module):
    """在线 PCEN 变换（使用 torchaudio's F.apply 提高效率）"""
    def __init__(self,
                 sample_rate=32000,
                 n_fft=1024,
                 hop_length=320,
                 win_length=None,
                 n_mels=80,
                 f_min=0.0,
                 f_max=None,
                 alpha=0.98,
                 delta=2.0,
                 smooth=0.04,
                 eps=1e-6,
                 trainable=False):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max or (sample_rate // 2)
        self.eps = eps

        # 预计算 Mel 滤波器组
        mel_fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_fft // 2 + 1,
            f_min=f_min,
            f_max=self.f_max,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm='slaney',
        )
        self.register_buffer('mel_fbank', mel_fb)  # (n_freqs, n_mels)

        if trainable:
            self.alpha = nn.Parameter(torch.tensor(alpha))
            self.delta = nn.Parameter(torch.tensor(delta))
            self.smooth = nn.Parameter(torch.tensor(smooth))
        else:
            self.register_buffer('alpha', torch.tensor(alpha))
            self.register_buffer('delta', torch.tensor(delta))
            self.register_buffer('smooth', torch.tensor(smooth))

    def forward(self, waveforms):
        if waveforms.dim() == 3:
            waveforms = waveforms.squeeze(1)

        # STFT → 幅度谱
        spec = torch.stft(
            waveforms,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length, device=waveforms.device),
            return_complex=True,
        )
        # 能量谱
        E = torch.abs(spec) ** 2  # (batch, freq, time)

        # 转置为 (batch, time, freq) 以便 tensordot
        E = E.transpose(1, 2)  # (batch, time, freq)
        E = torch.matmul(E, self.mel_fbank)  # (batch, time, n_mels)
        E = E.transpose(1, 2)  # (batch, n_mels, time)

        # PCEN
        alpha = torch.abs(self.alpha)
        delta = torch.abs(self.delta)
        s = torch.abs(self.smooth)

        # IIR 时间平滑
        batch, n_mels, time = E.shape
        E_t = E.transpose(1, 2)  # (batch, time, n_mels)
        M = []
        prev = E_t[:, 0, :]
        M.append(prev)
        for t in range(1, time):
            prev = (1.0 - s) * prev + s * E_t[:, t, :]
            M.append(prev)
        M = torch.stack(M, dim=1)
        M = M.transpose(1, 2)

        denominator = self.eps + torch.pow(M, alpha) + torch.pow(s, alpha)
        denominator = torch.clamp(denominator, min=self.eps)
        pcen = E / denominator
        pcen = torch.pow(pcen, delta) - torch.pow(s, delta)
        pcen = torch.clamp(pcen, min=0.0)

        # 归一化
        pcen = pcen - pcen.mean(1, keepdim=True)

        return pcen