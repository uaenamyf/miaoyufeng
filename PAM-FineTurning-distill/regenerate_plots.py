import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 读取已有指标数据
log_dir = 'log/experiment'
with open(os.path.join(log_dir, 'metrics.json'), 'r') as f:
    metrics = json.load(f)

epochs = metrics['epoch']

# 设置字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.major.width'] = 0.8
plt.rcParams['ytick.major.width'] = 0.8

max_epoch = max(epochs)

# 1. Accuracy曲线
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(epochs, metrics['source_accuracy'], 'b-o', linewidth=2, markersize=5,
        label='Source domain (Manual recoding)')
ax.plot(epochs, metrics['pam_accuracy'], 'r-s', linewidth=2, markersize=5,
        label='Target domain (PAM)')
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, label='Fine-tuning start')
ax.set_xlabel('Epoch', fontsize=16)
ax.set_ylabel('Accuracy', fontsize=16)
ax.tick_params(axis='both', labelsize=14)
ax.legend(fontsize=14, loc='best')
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.0)
ax.set_xlim(-0.5, max_epoch + 0.5)
plt.tight_layout()
plt.savefig(os.path.join(log_dir, 'accuracy_curve.svg'), format='svg', dpi=150)
plt.savefig(os.path.join(log_dir, 'accuracy_curve.png'), format='png', dpi=150)
plt.close()
print(f'Accuracy曲线已保存')

# 2. F1曲线
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(epochs, metrics['source_f1'], 'b-o', linewidth=2, markersize=5,
        label='Source Domain (Manual recoding)')
ax.plot(epochs, metrics['pam_f1'], 'r-s', linewidth=2, markersize=5,
        label='Target Domain (PAM)')
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, label='Fine-tuning Start')
ax.set_xlabel('Epoch', fontsize=16)
ax.set_ylabel('F1 Score', fontsize=16)
ax.tick_params(axis='both', labelsize=14)
ax.set_title('Catastrophic Forgetting: Source vs Target Domain F1 Score', fontsize=16, fontweight='bold')
ax.legend(fontsize=14, loc='best')
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.0)
ax.set_xlim(-0.5, max_epoch + 0.5)
plt.tight_layout()
plt.savefig(os.path.join(log_dir, 'f1_curve.svg'), format='svg', dpi=150)
plt.savefig(os.path.join(log_dir, 'f1_curve.png'), format='png', dpi=150)
plt.close()
print(f'F1曲线已保存')

# 3. 合并大图 (Accuracy + F1 上下排列)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

ax1.plot(epochs, metrics['source_accuracy'], 'b-o', linewidth=2, markersize=4,
         label='Source Domain (Manual recoding)')
ax1.plot(epochs, metrics['pam_accuracy'], 'r-s', linewidth=2, markersize=4,
         label='Target Domain (PAM)')
ax1.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
ax1.set_ylabel('Accuracy', fontsize=16)
ax1.tick_params(axis='both', labelsize=14)
ax1.set_title('Catastrophic Forgetting Experiment', fontsize=16, fontweight='bold')
ax1.legend(fontsize=14, loc='best')
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 1.0)
ax1.set_xlim(-0.5, max_epoch + 0.5)

ax2.plot(epochs, metrics['source_f1'], 'b-o', linewidth=2, markersize=4,
         label='Source Domain (Manual recoding)')
ax2.plot(epochs, metrics['pam_f1'], 'r-s', linewidth=2, markersize=4,
         label='Target Domain (PAM)')
ax2.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
ax2.set_xlabel('Epoch', fontsize=16)
ax2.set_ylabel('F1 Score', fontsize=16)
ax2.tick_params(axis='both', labelsize=14)
ax2.legend(fontsize=14, loc='best')
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 1.0)
ax2.set_xlim(-0.5, max_epoch + 0.5)

plt.tight_layout()
plt.savefig(os.path.join(log_dir, 'combined_curve.svg'), format='svg', dpi=150)
plt.close()
print(f'合并曲线已保存')

print('所有图片已重新生成！')