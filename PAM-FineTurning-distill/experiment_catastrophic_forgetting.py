import argparse
import functools
import json
import os
import time
from datetime import timedelta

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from loguru import logger
from visualdl import LogWriter

from macls.trainer import MAClsTrainer
from macls.utils.utils import add_arguments, print_arguments
from macls.utils.checkpoint import load_pretrained, save_checkpoint

parser = argparse.ArgumentParser(description='灾难性遗忘实验：PAM微调，双域评估')
add_arg = functools.partial(add_arguments, argparser=parser)
add_arg('configs',              str,    'configs/resnet_50_SE_ECA.yml',        '配置文件')
add_arg('data_augment_configs', str,    'configs/augmentation.yml',            '数据增强配置文件')
add_arg("use_gpu",              bool,   True,                                  '是否使用GPU训练')
add_arg('pretrained_model',     str,    'models/resnet_50_SE_ECA/Mel/fold4/resnet_50_SE_ECA_MelSpectrogram/best_model/model.pth', '预训练模型路径')
add_arg('pam_train_list',       str,    'dataset/PAM/train_list.txt',          'PAM训练数据列表')
add_arg('source_test_list',     str,    'dataset/test_list.txt',               '源域(人工录制)测试数据列表')
add_arg('pam_test_list',        str,    'dataset/PAM/test_list.txt',           'PAM测试数据列表')
add_arg('max_epoch',            int,    25,                                    '最大训练轮数')
add_arg('save_model_path',      str,    'models/experiment/',                  '模型保存路径')
add_arg('log_dir',              str,    'log/experiment/',                     '日志保存路径')
args = parser.parse_args()
print_arguments(args=args)

# 创建训练器
trainer = MAClsTrainer(configs=args.configs,
                       use_gpu=args.use_gpu,
                       data_augment_configs=args.data_augment_configs)

# 覆盖数据列表：用PAM训练，源域测试集作为默认测试集
trainer._train_list_override = args.pam_train_list
trainer._test_list_override = args.source_test_list

# 设置数据加载器
trainer._MAClsTrainer__setup_dataloader(is_train=True)

# 设置模型
trainer._MAClsTrainer__setup_model(input_size=trainer.audio_featurizer.feature_dim, is_train=True)

# 加载预训练模型（14分类人工录制数据训练好的）
trainer.model = load_pretrained(model=trainer.model,
                                pretrained_model=args.pretrained_model,
                                use_gpu=args.use_gpu)

# 训练参数
max_epoch = args.max_epoch
steps_per_epoch = len(trainer.train_loader)
trainer.max_step = steps_per_epoch * max_epoch
trainer.train_step = 0

# 日志目录
os.makedirs(args.log_dir, exist_ok=True)
writer = LogWriter(logdir=args.log_dir)

# 记录指标
metrics = {
    'epoch': [],
    'source_accuracy': [],
    'source_f1': [],
    'source_recall': [],
    'source_loss': [],
    'pam_accuracy': [],
    'pam_f1': [],
    'pam_recall': [],
    'pam_loss': [],
}

logger.info('=' * 70)
logger.info(f'灾难性遗忘实验开始')
logger.info(f'预训练模型: {args.pretrained_model}')
logger.info(f'PAM训练数据: {args.pam_train_list} ({len(trainer.train_dataset)} 条)')
logger.info(f'源域测试集: {args.source_test_list}')
logger.info(f'PAM测试集: {args.pam_test_list}')
logger.info(f'训练轮数: {max_epoch}')
logger.info('=' * 70)

# 训练前先评估一次初始状态（zero-shot）
logger.info('评估初始模型（微调前）...')
src_loss, src_acc, src_f1, src_recall = trainer.evaluate(test_list=args.source_test_list)
pam_loss, pam_acc, pam_f1, pam_recall = trainer.evaluate(test_list=args.pam_test_list)
logger.info(f'初始 | 源域: Acc={src_acc:.5f}, F1={src_f1:.5f} | PAM: Acc={pam_acc:.5f}, F1={pam_f1:.5f}')

metrics['epoch'].append(0)
metrics['source_accuracy'].append(src_acc)
metrics['source_f1'].append(src_f1)
metrics['source_recall'].append(src_recall)
metrics['source_loss'].append(src_loss)
metrics['pam_accuracy'].append(pam_acc)
metrics['pam_f1'].append(pam_f1)
metrics['pam_recall'].append(pam_recall)
metrics['pam_loss'].append(pam_loss)

# 训练循环
for epoch_id in range(1, max_epoch + 1):
    epoch_start = time.time()

    # 训练一个epoch（只在PAM数据上训练）
    trainer._MAClsTrainer__train_epoch(epoch_id=epoch_id, local_rank=0, writer=writer, nranks=0)

    # 评估源域（人工录制测试集）
    logger.info('=' * 70)
    src_loss, src_acc, src_f1, src_recall = trainer.evaluate(test_list=args.source_test_list)
    logger.info(f'[源域] Epoch {epoch_id}/{max_epoch}: Loss={src_loss:.5f}, '
                f'Acc={src_acc:.5f}, F1={src_f1:.5f}, Recall={src_recall:.5f}')

    # 评估PAM域
    pam_loss, pam_acc, pam_f1, pam_recall = trainer.evaluate(test_list=args.pam_test_list)
    logger.info(f'[PAM域] Epoch {epoch_id}/{max_epoch}: Loss={pam_loss:.5f}, '
                f'Acc={pam_acc:.5f}, F1={pam_f1:.5f}, Recall={pam_recall:.5f}')
    logger.info('=' * 70)

    # 记录指标
    metrics['epoch'].append(epoch_id)
    metrics['source_accuracy'].append(src_acc)
    metrics['source_f1'].append(src_f1)
    metrics['source_recall'].append(src_recall)
    metrics['source_loss'].append(src_loss)
    metrics['pam_accuracy'].append(pam_acc)
    metrics['pam_f1'].append(pam_f1)
    metrics['pam_recall'].append(pam_recall)
    metrics['pam_loss'].append(pam_loss)

    # 切换回训练模式
    trainer.model.train()

    # 保存模型检查点
    save_checkpoint(configs=trainer.configs, model=trainer.model,
                    optimizer=trainer.optimizer, amp_scaler=trainer.amp_scaler,
                    save_model_path=args.save_model_path, epoch_id=epoch_id,
                    accuracy=src_acc)

    epoch_time = time.time() - epoch_start
    logger.info(f'Epoch {epoch_id} 完成，耗时: {str(timedelta(seconds=int(epoch_time)))}')

# 保存指标到JSON
with open(os.path.join(args.log_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)

# ===== 生成SVG曲线图 =====
epochs = metrics['epoch']

# 设置字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.major.width'] = 0.8
plt.rcParams['ytick.major.width'] = 0.8

# 1. Accuracy曲线
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(epochs, metrics['source_accuracy'], 'b-o', linewidth=2, markersize=5,
        label='Source Domain (Manual recoding)')
ax.plot(epochs, metrics['pam_accuracy'], 'r-s', linewidth=2, markersize=5,
        label='Target Domain (PAM)')
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, label='Fine-tuning Start')
ax.set_xlabel('Epoch', fontsize=16)
ax.set_ylabel('Accuracy', fontsize=16)
ax.tick_params(axis='both', labelsize=14)
ax.set_title('Catastrophic Forgetting: Source vs Target Domain Accuracy', fontsize=16, fontweight='bold')
ax.legend(fontsize=14, loc='best')
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.0)
ax.set_xlim(-0.5, max_epoch + 0.5)
plt.tight_layout()
plt.savefig(os.path.join(args.log_dir, 'accuracy_curve.svg'), format='svg', dpi=150)
plt.savefig(os.path.join(args.log_dir, 'accuracy_curve.png'), format='png', dpi=150)
plt.close()
logger.info(f'Accuracy曲线已保存: {os.path.join(args.log_dir, "accuracy_curve.svg")}')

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
plt.savefig(os.path.join(args.log_dir, 'f1_curve.svg'), format='svg', dpi=150)
plt.savefig(os.path.join(args.log_dir, 'f1_curve.png'), format='png', dpi=150)
plt.close()
logger.info(f'F1曲线已保存: {os.path.join(args.log_dir, "f1_curve.svg")}')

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
plt.savefig(os.path.join(args.log_dir, 'combined_curve.svg'), format='svg', dpi=150)
plt.close()
logger.info(f'合并曲线已保存: {os.path.join(args.log_dir, "combined_curve.svg")}')

# 打印最终结果表格
print('\n' + '=' * 80)
print('灾难性遗忘实验 - 最终结果')
print('=' * 80)
print(f'{"Epoch":>6} | {"源域Acc":>10} | {"源域F1":>10} | {"PAM Acc":>10} | {"PAM F1":>10} | {"源域-PAM差距":>12}')
print('-' * 80)
for i in range(len(epochs)):
    gap = metrics['source_accuracy'][i] - metrics['pam_accuracy'][i]
    print(f'{epochs[i]:>6} | {metrics["source_accuracy"][i]:>10.4f} | '
          f'{metrics["source_f1"][i]:>10.4f} | {metrics["pam_accuracy"][i]:>10.4f} | '
          f'{metrics["pam_f1"][i]:>10.4f} | {gap:>12.4f}')
print('=' * 80)

# 计算关键指标
initial_src_acc = metrics['source_accuracy'][0]
final_src_acc = metrics['source_accuracy'][-1]
initial_pam_acc = metrics['pam_accuracy'][0]
final_pam_acc = metrics['pam_accuracy'][-1]
print(f'\n源域 Acc 变化: {initial_src_acc:.4f} → {final_src_acc:.4f} (变化: {final_src_acc - initial_src_acc:+.4f})')
print(f'PAM 域 Acc 变化: {initial_pam_acc:.4f} → {final_pam_acc:.4f} (变化: {final_pam_acc - initial_pam_acc:+.4f})')
print(f'灾难性遗忘程度 (源域Acc下降): {max(0, initial_src_acc - final_src_acc):.4f}')
print('=' * 80)

logger.info(f'实验完成！所有结果保存在 {args.log_dir}')