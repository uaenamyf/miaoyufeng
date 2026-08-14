import argparse
import functools
import os
import numpy as np
import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader, RandomSampler

from macls.trainer import MAClsTrainer
from macls.utils.utils import add_arguments, print_arguments
from macls.data_utils.collate_fn import collate_fn
from macls.data_utils.featurizer import AudioFeaturizer
from macls.data_utils.reader import MAClsDataset
from macls.models import build_model

# 设置字体
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

parser = argparse.ArgumentParser(description='t-SNE可视化脚本')
add_arg = functools.partial(add_arguments, argparser=parser)
add_arg('configs', str, 'configs/resnet_50_SE_ECA.yml', '配置文件')
add_arg('resume_model', str, 'models/New/resnet_50_SE_ECA/Mel/fold4/resnet_50_SE_ECA_MelSpectrogram/best_model/model.pth', '模型路径，如果为None则使用配置文件中的默认路径')
add_arg('use_gpu', bool, True, '是否使用GPU')
add_arg('max_samples', int, 3000, '每个类别最多使用的样本数，用于加速可视化')
add_arg('perplexity', int, 30, 't-SNE的困惑度参数')
add_arg('max_iter', int, 1000, 't-SNE的最大迭代次数')
add_arg('save_path', str, 'output/tsne_visualization.svg', '保存可视化结果的路径')
add_arg('use_test_set', bool, True, '是否使用测试集，False则使用训练集')
args = parser.parse_args()
print_arguments(args=args)

# 获取训练器
trainer = MAClsTrainer(configs=args.configs, use_gpu=args.use_gpu)

# 手动设置数据加载器（复制__setup_dataloader的逻辑）
trainer.audio_featurizer = AudioFeaturizer(
    feature_method=trainer.configs.preprocess_conf.feature_method,
    use_hf_model=trainer.configs.preprocess_conf.get('use_hf_model', False),
    method_args=trainer.configs.preprocess_conf.get('method_args', {})
)

dataset_args = trainer.configs.dataset_conf.get('dataset', {})
data_loader_args = trainer.configs.dataset_conf.get('dataLoader', {})

# 设置训练数据加载器
trainer.train_dataset = MAClsDataset(
    data_list_path=trainer.configs.dataset_conf.train_list,
    audio_featurizer=trainer.audio_featurizer,
    aug_conf=trainer.data_augment_configs,
    mode='train',
    **dataset_args
)
train_sampler = RandomSampler(trainer.train_dataset)
trainer.train_loader = DataLoader(
    dataset=trainer.train_dataset,
    collate_fn=collate_fn,
    sampler=train_sampler,
    **data_loader_args
)

# 设置测试数据加载器
data_loader_args = data_loader_args.copy()
data_loader_args['drop_last'] = False
data_loader_args['batch_size'] = trainer.configs.dataset_conf.eval_conf.batch_size
dataset_args = dataset_args.copy()
dataset_args['max_duration'] = trainer.configs.dataset_conf.eval_conf.max_duration

trainer.test_dataset = MAClsDataset(
    data_list_path=trainer.configs.dataset_conf.test_list,
    audio_featurizer=trainer.audio_featurizer,
    mode='eval',
    **dataset_args
)
trainer.test_loader = DataLoader(
    dataset=trainer.test_dataset,
    collate_fn=collate_fn,
    shuffle=False,
    **data_loader_args
)

# 加载模型
if args.resume_model is None:
    # 尝试从配置中推断模型路径
    model_name = trainer.configs.model_conf.model
    feature_method = trainer.configs.preprocess_conf.feature_method
    model_dir = f'models/{model_name}_{feature_method}/best_model'
    resume_model = os.path.join(model_dir, 'model.pth')
    if not os.path.exists(resume_model):
        resume_model = os.path.join(model_dir, 'model.state')
        if not os.path.exists(resume_model):
            raise FileNotFoundError(f'找不到模型文件，请指定resume_model参数')
else:
    resume_model = args.resume_model

if os.path.isdir(resume_model):
    resume_model = os.path.join(resume_model, 'model.pth')
    if not os.path.exists(resume_model):
        resume_model = os.path.join(os.path.dirname(resume_model), 'model.state')

assert os.path.exists(resume_model), f"{resume_model} 模型不存在！"

# 设置模型（手动设置，复制__setup_model的逻辑）
# 自动获取列表数量
if trainer.configs.model_conf.model_args.get('num_class', None) is None:
    trainer.configs.model_conf.model_args.num_class = len(trainer.class_labels)

# 获取模型
trainer.model = build_model(input_size=trainer.audio_featurizer.feature_dim, configs=trainer.configs)
trainer.model.to(trainer.device)

# 获取损失函数（虽然我们不需要，但为了完整性）
trainer.loss = torch.nn.CrossEntropyLoss()

# 加载模型权重
if resume_model.endswith('.state'):
    # 如果是.state文件，需要特殊处理
    checkpoint = torch.load(resume_model, map_location=trainer.device, weights_only=False)
    if 'model' in checkpoint:
        trainer.model.load_state_dict(checkpoint['model'])
    else:
        trainer.model.load_state_dict(checkpoint)
else:
    model_state_dict = torch.load(resume_model, map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(model_state_dict)

trainer.model.eval()
print(f'成功加载模型：{resume_model}')

# 选择数据集
if args.use_test_set:
    data_loader = trainer.test_loader
    dataset_name = 'Test Set'
else:
    data_loader = trainer.train_loader
    dataset_name = 'Training Set'

# 提取embedding和标签
embeddings = []
labels = []

# 获取模型名称
model_name = trainer.configs.model_conf.get('model', 'MultiScaleVoiceNet')
print(f'检测到模型类型：{model_name}')

print(f'正在从{dataset_name}提取特征...')
with torch.no_grad():
    for batch_id, (features, label, input_lens) in enumerate(tqdm(data_loader, desc='提取特征')):
        features = features.to(trainer.device)
        label = label.to(trainer.device).long()
        
        # 根据模型类型提取embedding（在分类层之前）
        if model_name == 'MultiScaleVoiceNet' or model_name == 'MultiScaleVoiceNet_NoSE':
            # MultiScaleVoiceNet结构：head -> xvector -> dropout -> fc
            x = features.permute(0, 2, 1)  # (B,T,F) => (B,F,T)
            x = trainer.model.head(x)
            x = trainer.model.xvector(x)
            x = trainer.model.dropout(x)
            embedding = x  # 维度: (batch_size, embd_dim)
        elif model_name == 'EcapaTdnn':
            # EcapaTdnn结构
            x = features.transpose(1, 2)  # (B,T,F) => (B,F,T)
            xl = []
            for layer in trainer.model.blocks:
                try:
                    x = layer(x, lengths=input_lens.to(trainer.device))
                except TypeError:
                    x = layer(x)
                xl.append(x)
            x = torch.cat(xl[1:], dim=1)
            x = trainer.model.mfa(x)
            x = trainer.model.asp(x)
            x = trainer.model.asp_bn(x)
            x = x.unsqueeze(2)
            x = trainer.model.fc(x).squeeze(-1)
            embedding = trainer.model.dropout(x)
        else:
            # 通用方法：使用hook捕获dropout层的输出
            embedding_output = [None]  # 使用列表以便在嵌套函数中修改
            
            def hook_fn(module, input, output):
                embedding_output[0] = output
            
            # 尝试注册hook到dropout层
            if hasattr(trainer.model, 'dropout'):
                handle = trainer.model.dropout.register_forward_hook(hook_fn)
                _ = trainer.model(features)
                handle.remove()
                if embedding_output[0] is not None:
                    embedding = embedding_output[0]
                else:
                    raise RuntimeError(f'无法从模型 {model_name} 提取embedding')
            else:
                # 最后的fallback：使用模型输出（不推荐，但可以作为临时方案）
                print(f'警告：模型 {model_name} 未实现embedding提取，使用模型输出作为embedding')
                embedding = trainer.model(features)
        
        embeddings.append(embedding.cpu().numpy())
        labels.append(label.cpu().numpy())
        
        # 如果样本数足够，可以提前停止
        total_samples = len(embeddings) * data_loader.batch_size
        max_total = args.max_samples * len(trainer.class_labels) if args.max_samples > 0 else float('inf')
        if total_samples >= max_total:
            break

# 合并所有batch
embeddings = np.concatenate(embeddings, axis=0)
labels = np.concatenate(labels, axis=0)

# 限制每个类别的样本数
print(f'提取了 {len(embeddings)} 个样本')
if args.max_samples > 0:
    print(f'限制每个类别最多 {args.max_samples} 个样本...')
    selected_indices = []
    for label_id in range(len(trainer.class_labels)):
        label_indices = np.where(labels == label_id)[0]
        if len(label_indices) > args.max_samples:
            selected = np.random.choice(label_indices, args.max_samples, replace=False)
        else:
            selected = label_indices
        selected_indices.extend(selected)
    
    selected_indices = np.array(selected_indices)
    embeddings = embeddings[selected_indices]
    labels = labels[selected_indices]
    print(f'采样后剩余 {len(embeddings)} 个样本')

# 获取标签名称（用于后续显示）
label_names = [trainer.class_labels[label_id] for label_id in labels]

# 执行t-SNE降维
print('正在执行t-SNE降维...')
tsne = TSNE(n_components=2, 
            perplexity=args.perplexity, 
            max_iter=args.max_iter, 
            random_state=42,
            verbose=1)
embeddings_2d = tsne.fit_transform(embeddings)

# 可视化
print('正在生成可视化图像...')
# 使用宽图，左侧为正方形主图，右侧为图例
fig, ax = plt.subplots(figsize=(16, 10))
fig.subplots_adjust(left=0.08, right=0.55, wspace=0.3)

# 为每个类别分配颜色
unique_labels = np.unique(labels)
colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
if len(unique_labels) > 20:
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    # 如果类别超过20个，使用更多颜色
    additional_colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels) - 20))
    colors = np.vstack([colors, additional_colors])

# 绘制散点图
for i, label_id in enumerate(unique_labels):
    mask = labels == label_id
    ax.scatter(embeddings_2d[mask, 0], 
               embeddings_2d[mask, 1], 
               c=[colors[i]], 
               label=trainer.class_labels[label_id],
               alpha=0.6,
               s=20)

ax.set_xlabel('t-SNE 1', fontsize=16)
ax.set_ylabel('t-SNE 2', fontsize=16)
ax.tick_params(axis='both', labelsize=14)
ax.set_aspect('equal', adjustable='box')
# 统一横纵轴的范围和刻度，确保起点和间距一致
x_lim = ax.get_xlim()
y_lim = ax.get_ylim()
overall_min = min(x_lim[0], y_lim[0])
overall_max = max(x_lim[1], y_lim[1])
ax.set_xlim(overall_min, overall_max)
ax.set_ylim(overall_min, overall_max)
ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=16, markerscale=2, framealpha=0.8)
ax.grid(True, alpha=0.3)

# 保存图像
os.makedirs(os.path.dirname(args.save_path) if os.path.dirname(args.save_path) else '.', exist_ok=True)
plt.savefig(args.save_path, bbox_inches='tight')
print(f'可视化结果已保存到：{args.save_path}')

# 也保存一个没有图例的版本（如果类别太多）
if len(unique_labels) > 15:
    plt.figure(figsize=(10, 10))
    for i, label_id in enumerate(unique_labels):
        mask = labels == label_id
        plt.scatter(embeddings_2d[mask, 0], 
                    embeddings_2d[mask, 1], 
                    c=[colors[i]], 
                    alpha=0.6,
                    s=20)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.tick_params(axis='both', labelsize=10)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path_no_legend = args.save_path.replace('.svg', '_no_legend.svg')
    plt.savefig(save_path_no_legend, bbox_inches='tight')
    print(f'无图例版本已保存到：{save_path_no_legend}')

plt.close()
print('完成！')

