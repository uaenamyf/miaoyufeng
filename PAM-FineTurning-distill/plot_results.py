import matplotlib.pyplot as plt
import numpy as np

# ---- 论文字体设置 (Times New Roman 新罗马) ----
import matplotlib.font_manager as fm
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.0           # 坐标轴线宽
plt.rcParams['xtick.major.width'] = 0.8        # 刻度线宽
plt.rcParams['ytick.major.width'] = 0.8

# 数据
ratios = ['1:9', '2:8', '3:7', '4:6', '5:5', '6:4', '7:3', '8:2']
acc = [0.4512, 0.5879, 0.5942, 0.6295, 0.6854, 0.7456, 0.7203, 0.6879]
test_acc = [0.9264, 0.9264, 0.9286, 0.9267, 0.9282, 0.9267, 0.9246, 0.9253]

x = np.arange(len(ratios))
bar_width = 0.30
gap = 0.10  # 柱子间距（再增大一点让柱子更分开）

fig, ax = plt.subplots(figsize=(8, 5.5))

# 左侧柱状图 - Train Accuracy
offset1 = -(bar_width + gap / 2)
bars1 = ax.bar(x + offset1, acc, bar_width,
               label='PAM dataset Accuracy', color='#4A90D9', edgecolor='black', linewidth=0.8)

# 右侧柱状图 - Test Accuracy
offset2 = gap / 2
bars2 = ax.bar(x + offset2, test_acc, bar_width,
               label='Source dataset Accuracy', color='#E8846A', edgecolor='black', linewidth=0.8)

# 坐标轴标签
ax.set_xlabel('Train:test split ratio', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)

# X 轴刻度 (对齐到蓝色和橙色柱子中间)
ax.set_xticks(x-0.5 * bar_width)
ax.set_xticklabels(ratios, fontsize=12)

# Y 轴刻度字体大小
ax.tick_params(axis='y', labelsize=12)

# 调整 Y 轴范围，给顶部标签留出更多空间
ax.set_ylim(0, 1.08)
ax.set_yticks(np.arange(0, 1.01, 0.2))

# 网格（浅灰色虚线）
ax.grid(axis='y', alpha=0.25, linestyle='--', linewidth=0.5, color='gray')

# 数值标签（百分比形式，保留一位小数），调整位置避免重叠
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2., height + 0.015,
            f'{height * 100:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

for bar in bars2:
    height = bar.get_height()
    # 对于较高的柱子，调整标签位置避免重叠
    y_offset = 0.018 if height > 0.9 else 0.015
    ax.text(bar.get_x() + bar.get_width() / 2., height + y_offset,
            f'{height * 100:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

# 图例 (放在右下空白区域，避免遮挡柱子)
leg = ax.legend(loc='lower right', fontsize=10.5,
                frameon=True, fancybox=False, edgecolor='black')
leg.get_frame().set_linewidth(0.8)

plt.tight_layout()
plt.savefig('output/images/results_bar_chart.svg', bbox_inches='tight')
print("图表已保存至 output/images/results_bar_chart.svg")
plt.close()
