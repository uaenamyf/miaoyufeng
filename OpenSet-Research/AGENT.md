# AGENT.md

## 项目概述
这个工程是一个基于音频分类的训练与推理项目，核心目标是把原始音频或预提取特征输入到深度学习模型中，完成类别识别、模型评估和结果可视化。仓库同时支持单次划分训练和五折交叉验证，也支持直接对音频进行推理。

## 工程架构

###须知

- 深度学习运行环境终端命令: micromamba activate deeplearning。每次执行代码时请运行这个环境，包括下载包时。
- 每次运行代码时，需要指定GPU，命令为: CUDA_VISIBLE_DEVICES=3 python xxxx.py

### 顶层脚本
顶层脚本是整个工作流的入口，职责分工很清晰：

- [create_data.py](create_data.py) 负责从原始音频目录生成训练/测试列表和标签列表，也支持五折交叉验证的数据划分。
- [extract_features.py](extract_features.py) 负责把音频列表转换成可复用的 .npy 特征，并生成对应的特征列表文件。
- [train.py](train.py) 负责训练模型，支持单次训练和五折交叉验证训练。
- [eval.py](eval.py) 负责加载已训练模型并在测试集上评估，输出 loss、accuracy、F1、recall 等指标。
- [infer.py](infer.py) 负责单音频推理，输入音频路径，输出预测标签和置信度。
- [visualize_tsne.py](visualize_tsne.py) 用于特征可视化分析，辅助理解不同类别的分布。

### 配置目录
([configs](configs)) 下保存的是实验配置，决定一次实验怎么跑：

- 数据集配置：训练集、测试集、标签文件、采样率、最大/最小时长、batch size 等。
- 特征配置：使用 MelSpectrogram、MFCC、Fbank 等哪种特征，或是否切换到 HuggingFace 特征模型。
- 模型配置：选择具体网络，如 ResNet、ECAPA-TDNN、CAMPPlus、ERes2Net、PANNS、TDNN 等。
- 优化器和调度器配置：学习率、权重衰减、warmup、最大轮数等。
- 数据增强配置：语速、音量、噪声、混响、SpecAug 等增强策略。

### dataset 目录
([dataset](dataset)) 是数据与中间产物的主要工作区：

- [dataset/audio](dataset/audio) 存放原始音频，按类别分文件夹。
- [dataset/fold](dataset/fold) 存放数据划分文件，例如 train_list.txt、test_list.txt、label_list.txt。
- [dataset/features](dataset/features) 存放提取后的 .npy 特征，便于重复训练和交叉验证。
- [dataset/PAM](dataset/PAM) 被动声学监测数据，是需要对训练后的模型做测试的数据。

### macls 包
([macls](macls)) 是项目的核心实现层，所有训练、推理、特征提取、模型构建都由这里承接：

- [macls/trainer.py](macls/trainer.py) 是训练与评估的总控类，负责数据加载、特征提取、模型构建、优化器、学习率调度、验证、保存 checkpoint 和导出特征。
- [macls/predict.py](macls/predict.py) 是推理入口，负责音频预处理、特征生成、模型加载和单条/批量预测。
- [macls/data_utils](macls/data_utils) 负责数据集读取、特征器和 batch 组装。
- [macls/models](macls/models) 负责具体网络结构的注册与构建，支持通过配置动态切换模型。
- [macls/optimizer](macls/optimizer) 负责优化器和学习率策略。
- [macls/losses](macls/losses) 负责损失函数定义。
- [macls/metric](macls/metric) 负责评估指标计算。
- [macls/utils](macls/utils) 负责参数打印、配置转换、checkpoint 保存与加载、混淆矩阵绘制等通用功能。

## 数据流
这个项目的数据流基本是：

1. 原始音频放入 [dataset/audio](dataset/audio)。
2. 通过 [create_data.py](create_data.py) 生成训练/测试列表和标签列表。
3. 需要时通过 [extract_features.py](extract_features.py) 导出离线特征。
4. 通过 [train.py](train.py) 读取列表、提取特征、训练模型并保存权重。
5. 通过 [eval.py](eval.py) 在验证/测试集上计算指标。
6. 通过 [infer.py](infer.py) 对单个音频做最终预测。

## 这个工程的作用
这个仓库的作用不是通用音频处理库，而是一个面向实验和训练的完整声音分类工程。它把“数据划分、特征提取、模型训练、模型评估、推理部署”串成了一条完整流水线，适合做以下事情：

- 比较不同音频特征的效果。
- 比较不同网络结构的效果。
- 做五折交叉验证，统计更稳定的实验结果。
- 对单条音频做快速预测。
- 将离线特征缓存下来，提高重复实验效率。

## 维护时的约定

- 优先通过配置文件调整实验参数，避免硬编码。
- 训练、评估、推理都应保持与配置中的数据列表和标签列表一致。
- 如果使用五折交叉验证，先确保 [dataset/fold](dataset/fold) 下的 fold0 到 fold4 都已生成。
- 如果切换到预提取特征模式，先运行 [extract_features.py](extract_features.py)，再让训练脚本读取 *_features.txt。
- 新增模型时，应在 [macls/models](macls/models) 中完成注册，并确保配置文件里的 model 名称可被 build_model 正确解析。

## 给后续代理的提示
在这个仓库里做修改时，优先检查：

- 配置文件是否已经覆盖了需求。
- 数据列表文件是否存在且路径正确。
- 模型、特征、数据增强三层是否保持一致。
- 训练、评估、推理是否都共享同一套标签顺序。