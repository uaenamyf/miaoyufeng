#!/usr/bin/env python3
"""
Threshold Trade-off: Known Rej vs Unknown Rej
CE vs EOS (only_12_known_raw), MSP vs Entropy vs Energy
数据从 experiments/only_12_known_raw/results.md 解析 (5-fold 均值)
输出: experiments/only_12_known_raw/threshold_tradeoff.svg / .png
样式与 eos_core 的 plot_threshold_tradeoff.py 一致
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

N_FOLDS = 5
TPRS = ['0.95', '0.90', '0.85', '0.80']
RESULTS_PATH = Path(__file__).parent / 'results.md'
OUT_DIR = Path(__file__).parent


def load_model(model):
    """从 results.md 解析数据 (格式: | TPR | CE_msp | AUROC | AU_OSCR | FPR95 | KRR | URR | ...)"""
    with open(RESULTS_PATH) as f:
        text = f.read()

    result = {}
    for method in ['msp', 'entropy', 'energy']:
        points = []
        model_tag = model.upper()  # results.md 中 Method 列为 CE_msp / EOS_entropy (大写)
        for tpr in TPRS:
            # 匹配: | 0.95 | CE_msp | 0.8438±0.0220 | 0.8044±0.0195 | 0.4646±0.0497 | 0.0518±0.0052 | 0.2784±0.0564 | ...
            pattern = (rf'\|\s*{tpr}\s*\|\s*{model_tag}_{method}\s*\|\s*[\d.]+±[\d.]+\s*\|\s*'
                       rf'[\d.]+±[\d.]+\s*\|\s*[\d.]+±[\d.]+\s*\|\s*([\d.]+)±[\d.]+\s*\|\s*'
                       rf'([\d.]+)±[\d.]+\s*\|')
            match = re.search(pattern, text)
            if match:
                krr = float(match.group(1)) * 100   # 转百分比
                urr = float(match.group(2)) * 100
                points.append((krr, urr))
            else:
                print(f'  [WARN] 未匹配: {model}_{method} TPR={tpr}')
        key = method.capitalize() if method != 'msp' else 'Msp'
        result[key] = points
    return result


print(f'解析数据: {RESULTS_PATH}')
ce = load_model('ce')
eos = load_model('eos')

colors = {'Msp': '#1f77b4', 'Entropy': '#2ca02c', 'Energy': '#ff7f0e'}
linestyles = {'CE': '-', 'EOS': '--'}
markers = {'Msp': 'o', 'Entropy': 's', 'Energy': '^'}

fig, ax = plt.subplots(figsize=(10, 7), dpi=150)

# CE (实线)
for method in ['Msp', 'Entropy', 'Energy']:
    pts = ce[method]
    ax.plot([p[0] for p in pts], [p[1] for p in pts],
            color=colors[method], linestyle=linestyles['CE'], marker=markers[method],
            linewidth=2, markersize=6, label=f'CE {method}', alpha=0.85)

# EOS (虚线)
for method in ['Msp', 'Entropy', 'Energy']:
    pts = eos[method]
    ax.plot([p[0] for p in pts], [p[1] for p in pts],
            color=colors[method], linestyle=linestyles['EOS'], marker=markers[method],
            linewidth=2, markersize=6, label=f'EOS {method}', alpha=0.85)

ax.set_xlabel('Known class rejection rate (%)', fontsize=12, fontweight='bold')
ax.set_ylabel('Unknown class rejection rate (%)', fontsize=12, fontweight='bold')
ax.set_xlim(2, 23)
ax.set_ylim(-2, 102)
ax.grid(True, alpha=0.3, linestyle='--')

# TPR 竖线 (用 CE Msp 的 KRR x 位置)
for i, tpr in enumerate([0.95, 0.90, 0.85, 0.80]):
    x_pos = ce['Msp'][i][0]
    ax.axvline(x=x_pos, color='gray', linestyle=':', alpha=0.3)
    ax.text(x_pos, 98, f'TPR={tpr:.2f}', ha='center', va='bottom',
            fontsize=9, color='gray', fontweight='bold')

# 图例
legend_elements = [
    Line2D([0], [0], color='black', linestyle='-', lw=2, label='CE (Solid)'),
    Line2D([0], [0], color='black', linestyle='--', lw=2, label='EOS (Dashed)'),
    Line2D([0], [0], color='white', lw=0, label=''),
]
for method in ['Msp', 'Entropy', 'Energy']:
    legend_elements.append(Line2D([0], [0], color=colors[method], marker=markers[method],
                                  linestyle='-', lw=2, markersize=7, label=method))
ax.legend(handles=legend_elements, loc='lower right', bbox_to_anchor=(1.0, 0.05),
          fontsize=10, framealpha=0.9, fancybox=True)

plt.tight_layout()
for fmt in ['svg', 'png']:
    p = OUT_DIR / f'threshold_tradeoff.{fmt}'
    kwargs = {'format': fmt, 'bbox_inches': 'tight'}
    if fmt == 'png':
        kwargs['dpi'] = 150
    plt.savefig(p, **kwargs)
    print(f'✓ {fmt.upper()}: {p}')
plt.close()
