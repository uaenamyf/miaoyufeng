#!/usr/bin/env python3
"""
Threshold Trade-off: Known Rej vs Unknown Rej — U-M / U-P subsets
only_12_known_raw: CE vs EOS, MSP vs Entropy vs Energy
数据从 experiments/only_12_known_raw/result_U-M_U-P.md 解析 (5-fold 均值)
输出:
  - experiments/only_12_known_raw/threshold_tradeoff_UM.svg / .png  (U-M = manual)
  - experiments/only_12_known_raw/threshold_tradeoff_UP.svg / .png  (U-P = pam)
样式与 plot_threshold_tradeoff.py (results.md 版) 一致
"""
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

RESULTS_PATH = Path(__file__).parent / 'result_U-M_U-P.md'
OUT_DIR = Path(__file__).parent

SUBSETS = {
    'UM': ('U-M (Manual)', 'U-M (Manual: ns-2 + zwy-5, 708)'),
    'UP': ('U-P (PAM)', 'U-P (PAM: pam_raw, 1749)'),
}

MODELS = ['CE', 'EOS']
METHODS = ['Msp', 'Entropy', 'Energy']

# 行格式: | MSP | 0.95 | 87.5±2.6 | 61.1±3.4 | 5.2±0.5 | 32.8±6.6 | 89.5±0.7 |
ROW_RE = re.compile(
    r'\|\s*(MSP|ENTROPY|ENERGY)\s*\|\s*([\d.]+)\s*\|\s*[\d.]+±[\d.]+\s*\|\s*[\d.]+±[\d.]+\s*\|\s*'
    r'([\d.]+)±[\d.]+\s*\|\s*([\d.]+)±[\d.]+\s*\|\s*[\d.]+±[\d.]+\s*\|'
)


def parse_subset(text, subset_header):
    """解析 md 中某个 ## 段，返回 {model: {method_lower: [(krr, urr), ...4 点]}}"""
    m = re.search(rf'## {re.escape(subset_header)}\n(.*?)(?=\n## |\Z)', text, re.S)
    if not m:
        raise ValueError(f'未找到段落: {subset_header}')
    section = m.group(1)

    result = {}
    for model in MODELS:
        mm = re.search(rf'### {model} Model\n(.*?)(?=\n### |\Z)', section, re.S)
        if not mm:
            raise ValueError(f'未找到段落: {subset_header} / {model} Model')
        block = mm.group(1)
        result[model] = {method.lower(): [] for method in METHODS}
        for row in ROW_RE.finditer(block):
            method = row.group(1).lower()
            krr = float(row.group(3))          # Known rejection rate (%)
            urr = float(row.group(4))          # Unknown rejection rate (%)
            result[model][method].append((krr, urr))
        for method in METHODS:
            n = len(result[model][method.lower()])
            if n != 4:
                print(f'  [WARN] {subset_header}/{model}/{method}: 仅 {n} 个点')
    return result


colors = {'Msp': '#1f77b4', 'Entropy': '#2ca02c', 'Energy': '#ff7f0e'}
linestyles = {'CE': '-', 'EOS': '--'}
markers = {'Msp': 'o', 'Entropy': 's', 'Energy': '^'}


def draw(data, subset_name, tag, out_name):
    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)

    for model in MODELS:
        for method in METHODS:
            pts = data[model][method.lower()]
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    color=colors[method], linestyle=linestyles[model],
                    marker=markers[method], linewidth=2, markersize=6,
                    label=f'{model} {method}', alpha=0.85)

    ax.set_xlabel('Known class rejection rate (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Unknown class rejection rate (%)', fontsize=12, fontweight='bold')
    ax.set_xlim(2, 23)
    ax.set_ylim(-2, 102)
    ax.grid(True, alpha=0.3, linestyle='--')

    # TPR 竖线 (用 CE Msp 的 KRR x 位置)
    for i, tpr in enumerate([0.95, 0.90, 0.85, 0.80]):
        x_pos = data['CE']['msp'][i][0]
        ax.axvline(x=x_pos, color='gray', linestyle=':', alpha=0.3)
        ax.text(x_pos, 98, f'TPR={tpr:.2f}', ha='center', va='bottom',
                fontsize=9, color='gray', fontweight='bold')

    legend_elements = [
        Line2D([0], [0], color='black', linestyle='-', lw=2, label='CE (Solid)'),
        Line2D([0], [0], color='black', linestyle='--', lw=2, label='EOS (Dashed)'),
        Line2D([0], [0], color='white', lw=0, label=''),
    ]
    for method in METHODS:
        legend_elements.append(Line2D([0], [0], color=colors[method], marker=markers[method],
                                      linestyle='-', lw=2, markersize=7, label=method))
    ax.legend(handles=legend_elements, loc='lower right', bbox_to_anchor=(1.0, 0.05),
              fontsize=10, framealpha=0.9, fancybox=True)

    plt.tight_layout()
    for fmt in ['svg', 'png']:
        p = OUT_DIR / f'{out_name}.{fmt}'
        kwargs = {'format': fmt, 'bbox_inches': 'tight'}
        if fmt == 'png':
            kwargs['dpi'] = 150
        plt.savefig(p, **kwargs)
        print(f'✓ {fmt.upper()}: {p}')
    plt.close()


print(f'解析数据: {RESULTS_PATH}')
text = RESULTS_PATH.read_text()

for tag, (header, display_name) in SUBSETS.items():
    data = parse_subset(text, header)
    out_name = f'threshold_tradeoff_{tag}'
    draw(data, display_name, tag, out_name)
    print(f'  → {display_name} 绘图完成')
