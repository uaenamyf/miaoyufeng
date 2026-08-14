import argparse
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def hz_to_mel(frequency_hz):
    return 2595.0 * np.log10(1.0 + frequency_hz / 700.0)


def mel_to_hz(mel_value):
    return 700.0 * (10.0 ** (mel_value / 2595.0) - 1.0)


def build_mel_filterbank(sample_rate, n_fft, n_mels, f_min=0.0, f_max=None):
    if f_max is None:
        f_max = sample_rate / 2

    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    filterbank = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)

    for mel_idx in range(n_mels):
        left, center, right = hz_points[mel_idx : mel_idx + 3]
        left_slope = (fft_freqs - left) / max(center - left, np.finfo(float).eps)
        right_slope = (right - fft_freqs) / max(right - center, np.finfo(float).eps)
        filterbank[mel_idx] = np.maximum(0.0, np.minimum(left_slope, right_slope))

        peak = filterbank[mel_idx].max()
        if peak > 0:
            filterbank[mel_idx] /= peak

    return fft_freqs, filterbank, hz_points


def plot_mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max, save_path, tick_fontsize):
    fft_freqs, filterbank, hz_points = build_mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max)

    plt.figure(figsize=(12, 7))
    cmap = plt.cm.viridis(np.linspace(0, 1, n_mels))

    for idx in range(n_mels):
        plt.plot(fft_freqs, filterbank[idx], color=cmap[idx], linewidth=1.2)

    for hz in hz_points[1:-1]:
        plt.axvline(hz, color='gray', linestyle='--', linewidth=0.7, alpha=0.3)

    plt.title(f'Mel triangular filter bank', fontsize=30)
    plt.xlabel('Frequency (Hz)', fontsize=24)
    plt.ylabel('Amplitude', fontsize=24)
    plt.tick_params(axis='both', labelsize=tick_fontsize)
    plt.xlim(f_min, f_max if f_max is not None else sample_rate / 2)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.25)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, format='svg', bbox_inches='tight')
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description='绘制 Mel 三角滤波器组图')
    parser.add_argument('--sample_rate', type=int, default=8000, help='采样率')
    parser.add_argument('--n_fft', type=int, default=512, help='FFT 点数')
    parser.add_argument('--n_mels', type=int, default=10, help='Mel 滤波器数量')
    parser.add_argument('--f_min', type=float, default=0.0, help='最低频率')
    parser.add_argument('--f_max', type=float, default=None, help='最高频率，默认采样率一半')
    parser.add_argument('--tick_fontsize', type=int, default=20, help='刻度字体大小')
    parser.add_argument('--save_path', type=str, default='/mnt/nfs_share/EC_DATABASE_QNAP/miaoyufeng/research-2/output/mel_filterbank.svg', help='保存路径')
    return parser.parse_args()


def main():
    args = parse_args()
    plot_mel_filterbank(
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        n_mels=args.n_mels,
        f_min=args.f_min,
        f_max=args.f_max,
        save_path=args.save_path,
        tick_fontsize=args.tick_fontsize,
    )
    print(f'已保存 Mel 三角滤波器组图到：{args.save_path}')


if __name__ == '__main__':
    main()