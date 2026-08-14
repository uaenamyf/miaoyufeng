import json
import os
import platform
import sys
import time
import uuid
import copy
import itertools
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import yaml
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler
from torchinfo import summary
from tqdm import tqdm
from loguru import logger
from visualdl import LogWriter
import matplotlib.pyplot as plt

from macls.data_utils.collate_fn import collate_fn
from macls.data_utils.featurizer import AudioFeaturizer
from macls.data_utils.reader import MAClsDataset
from macls.metric.metrics import accuracy
from macls.models import build_model
from macls.optimizer import build_optimizer, build_lr_scheduler
from macls.losses import DistillationLoss
from macls.utils.checkpoint import load_pretrained, load_checkpoint, save_checkpoint
from macls.utils.utils import dict_to_object, plot_confusion_matrix, print_arguments, convert_string_based_on_type


class MAClsTrainer(object):
    def __init__(self,
                 configs,
                 use_gpu=True,
                 data_augment_configs=None,
                 num_class=None,
                 overwrites=None,
                 log_level="info"):
        """声音分类训练工具类

        :param configs: 配置文件路径，或者模型名称，如果是模型名称则会使用默认的配置文件
        :param use_gpu: 是否使用GPU训练模型
        :param data_augment_configs: 数据增强配置字典或者其文件路径
        :param num_class: 分类大小，对应配置文件中的model_conf.model_args.num_class
        :param overwrites: 覆盖配置文件中的参数，比如"train_conf.max_epoch=100"，多个用逗号隔开
        :param log_level: 打印的日志等级，可选值有："debug", "info", "warning", "error"
        """
        if use_gpu:
            assert (torch.cuda.is_available()), 'GPU不可用'
            self.device = torch.device("cuda")
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
            self.device = torch.device("cpu")
        self.use_gpu = use_gpu
        self.log_level = log_level.upper()
        logger.remove()
        logger.add(sink=sys.stdout, level=self.log_level)
        # 读取配置文件
        if isinstance(configs, str):
            # 获取当前程序绝对路径
            absolute_path = os.path.dirname(__file__)
            # 获取默认配置文件路径
            config_path = os.path.join(absolute_path, f"configs/{configs}.yml")
            configs = config_path if os.path.exists(config_path) else configs
            with open(configs, 'r', encoding='utf-8') as f:
                configs = yaml.load(f.read(), Loader=yaml.FullLoader)
        self.configs = dict_to_object(configs)
        if num_class is not None:
            self.configs.model_conf.model_args.num_class = num_class
        # 覆盖配置文件中的参数
        if overwrites:
            overwrites = overwrites.split(",")
            for overwrite in overwrites:
                keys, value = overwrite.strip().split("=")
                attrs = keys.split('.')
                current_level = self.configs
                for attr in attrs[:-1]:
                    current_level = getattr(current_level, attr)
                before_value = getattr(current_level, attrs[-1])
                setattr(current_level, attrs[-1], convert_string_based_on_type(before_value, value))
        # 打印配置信息
        print_arguments(configs=self.configs)
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.audio_featurizer = None
        self.train_dataset = None
        self.train_loader = None
        self.test_dataset = None
        self.test_loader = None
        self.amp_scaler = None
        # 读取数据增强配置文件
        if isinstance(data_augment_configs, str):
            with open(data_augment_configs, 'r', encoding='utf-8') as f:
                data_augment_configs = yaml.load(f.read(), Loader=yaml.FullLoader)
            print_arguments(configs=data_augment_configs, title='数据增强配置')
        self.data_augment_configs = dict_to_object(data_augment_configs)
        # 获取分类标签
        with open(self.configs.dataset_conf.label_list_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        self.class_labels = [l.replace('\n', '') for l in lines]
        if platform.system().lower() == 'windows':
            self.configs.dataset_conf.dataLoader.num_workers = 0
            logger.warning('Windows系统不支持多线程读取数据，已自动关闭！')
        if self.configs.preprocess_conf.get('use_hf_model', False):
            self.configs.dataset_conf.dataLoader.num_workers = 0
            logger.warning('使用HuggingFace模型不支持多线程进行特征提取，已自动关闭！')
        self.max_step, self.train_step = None, None
        self.train_loss, self.train_acc = None, None
        self.train_eta_sec = None
        self.eval_loss, self.eval_acc = None, None
        self.eval_f1, self.eval_recall = None, None
        self.test_log_step, self.train_log_step = 0, 0
        self.stop_train, self.stop_eval = False, False
        self._train_list_override = None
        self._test_list_override = None
        self.finetune_conf = None
        self.teacher_model = None
        self.ce_loss = None
        self.kd_loss = None

    @staticmethod
    def _infer_labels_from_list(data_list_path):
        """从数据列表中解析标签集合。"""
        labels = set()
        if data_list_path is None or not os.path.isfile(data_list_path):
            return []
        try:
            with open(data_list_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    try:
                        labels.add(int(parts[1]))
                    except ValueError:
                        continue
        except Exception as e:
            logger.warning(f'读取标签列表失败：{data_list_path}, error: {e}')
            return []
        return sorted(labels)

    def __setup_dataloader(self, is_train=False):
        """ 获取数据加载器

        :param is_train: 是否获取训练数据
        """
        # 获取特征器
        self.audio_featurizer = AudioFeaturizer(feature_method=self.configs.preprocess_conf.feature_method,
                                                use_hf_model=self.configs.preprocess_conf.get('use_hf_model', False),
                                                method_args=self.configs.preprocess_conf.get('method_args', {}))

        dataset_args = self.configs.dataset_conf.get('dataset', {})
        data_loader_args = self.configs.dataset_conf.get('dataLoader', {})
        train_list = self._train_list_override if self._train_list_override is not None else self.configs.dataset_conf.train_list
        test_list = self._test_list_override if self._test_list_override is not None else self.configs.dataset_conf.test_list
        if is_train:
            self.train_dataset = MAClsDataset(data_list_path=train_list,
                                              audio_featurizer=self.audio_featurizer,
                                              aug_conf=self.data_augment_configs,
                                              mode='train',
                                              **dataset_args)
            # 设置支持多卡训练
            train_sampler = RandomSampler(self.train_dataset)
            if torch.cuda.device_count() > 1:
                # 设置支持多卡训练
                train_sampler = DistributedSampler(dataset=self.train_dataset)
            self.train_loader = DataLoader(dataset=self.train_dataset,
                                           collate_fn=collate_fn,
                                           sampler=train_sampler,
                                           **data_loader_args)
        # 获取测试数据
        data_loader_args.drop_last = False
        dataset_args.max_duration = self.configs.dataset_conf.eval_conf.max_duration
        data_loader_args.batch_size = self.configs.dataset_conf.eval_conf.batch_size
        self.test_dataset = MAClsDataset(data_list_path=test_list,
                                         audio_featurizer=self.audio_featurizer,
                                         mode='eval',
                                         **dataset_args)
        self.test_loader = DataLoader(dataset=self.test_dataset,
                                      collate_fn=collate_fn,
                                      shuffle=False,
                                      **data_loader_args)

    def extract_features(self, save_dir='dataset/features', max_duration=100, train_list=None, test_list=None):
        """ 提取特征保存文件

        :param save_dir: 保存路径
        :param max_duration: 提取特征的最大时长，避免过长显存不足，单位秒
        :param train_list: 可选，覆盖配置中的训练列表路径（用于五折等）
        :param test_list: 可选，覆盖配置中的测试列表路径
        """
        if train_list is not None:
            self._train_list_override = train_list
        if test_list is not None:
            self._test_list_override = test_list
        self.audio_featurizer = AudioFeaturizer(feature_method=self.configs.preprocess_conf.feature_method,
                                                use_hf_model=self.configs.preprocess_conf.get('use_hf_model', False),
                                                method_args=self.configs.preprocess_conf.get('method_args', {}))
        dataset_args = self.configs.dataset_conf.get('dataset', {})
        dataset_args.max_duration = max_duration
        data_loader_args = self.configs.dataset_conf.get('dataLoader', {})
        data_loader_args.drop_last = False
        _train = self._train_list_override if self._train_list_override is not None else self.configs.dataset_conf.train_list
        _test = self._test_list_override if self._test_list_override is not None else self.configs.dataset_conf.test_list
        for data_list in [_train, _test]:
            test_dataset = MAClsDataset(data_list_path=data_list,
                                        audio_featurizer=self.audio_featurizer,
                                        mode='extract_feature',
                                        **dataset_args)
            test_loader = DataLoader(dataset=test_dataset,
                                     collate_fn=collate_fn,
                                     shuffle=False,
                                     **data_loader_args)
            save_data_list = data_list.replace('.txt', '_features.txt')
            with open(save_data_list, 'w', encoding='utf-8') as f:
                for features, labels, input_lens in tqdm(test_loader):
                    for i in range(len(features)):
                        feature, label, input_len = features[i], labels[i], input_lens[i]
                        feature = feature.numpy()[:input_len]
                        label = int(label)
                        save_path = os.path.join(save_dir, str(label),
                                                 f'{str(uuid.uuid4())}.npy').replace('\\', '/')
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        np.save(save_path, feature)
                        f.write(f'{save_path}\t{label}\n')
            logger.info(f'{data_list}列表中的数据已提取特征完成，新列表为：{save_data_list}')

    def __setup_model(self, input_size, is_train=False):
        """ 获取模型

        :param input_size: 模型输入特征大小
        :param is_train: 是否获取训练模型
        """
        # 自动获取列表数量
        if self.configs.model_conf.model_args.get('num_class', None) is None:
            self.configs.model_conf.model_args.num_class = len(self.class_labels)
        # 获取模型
        self.model = build_model(input_size=input_size, configs=self.configs)
        self.model.to(self.device)
        if self.log_level == "DEBUG" or self.log_level == "INFO":
            # 打印模型信息，98是长度，这个取决于输入的音频长度
            summary(self.model, input_size=(1, 98, input_size))
        # 使用Pytorch2.0的编译器
        if self.configs.train_conf.use_compile and torch.__version__ >= "2" and platform.system().lower() == 'windows':
            self.model = torch.compile(self.model, mode="reduce-overhead")
        # print(self.model)
        # 获取损失函数
        label_smoothing = self.configs.train_conf.get('label_smoothing', 0.0)
        loss_type = self.configs.train_conf.get('loss_type', 'CrossEntropyLoss')
        self.ce_loss = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.kd_loss = DistillationLoss(temperature=self.configs.train_conf.get('distill_temperature', 4.0))
        
        if loss_type == 'FocalLoss':
            from macls.losses import FocalLoss, WeightedFocalLoss
            loss_args = self.configs.train_conf.get('loss_args', {})
            alpha = loss_args.get('alpha', 1.0)
            gamma = loss_args.get('gamma', 2.0)
            class_weights = loss_args.get('class_weights', None)
            
            if class_weights is not None:
                self.loss = WeightedFocalLoss(
                    class_weights=class_weights,
                    alpha=alpha,
                    gamma=gamma,
                    label_smoothing=label_smoothing
                )
            else:
                self.loss = FocalLoss(
                    alpha=alpha,
                    gamma=gamma,
                    label_smoothing=label_smoothing
                )
            logger.info(f'使用Focal Loss: alpha={alpha}, gamma={gamma}, class_weights={class_weights}')
        else:
            self.loss = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
            logger.info(f'使用CrossEntropyLoss: label_smoothing={label_smoothing}')
        if is_train:
            if self.configs.train_conf.enable_amp:
                self.amp_scaler = torch.GradScaler(init_scale=1024)
            # 获取优化方法
            self.optimizer = build_optimizer(params=self.model.parameters(), configs=self.configs)
            # 学习率衰减函数
            self.scheduler = build_lr_scheduler(optimizer=self.optimizer, step_per_epoch=len(self.train_loader),
                                                configs=self.configs)

    def _get_core_model(self, model=None):
        model = model if model is not None else self.model
        return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model

    def _set_requires_grad(self, module, requires_grad):
        for param in module.parameters():
            param.requires_grad = requires_grad

    def _apply_finetune_freeze(self):
        if self.finetune_conf is None or not self.finetune_conf.get('enable', False):
            return
        model = self._get_core_model()
        freeze_mode = self.finetune_conf.get('freeze_mode', 'head_only')
        if freeze_mode == 'head_only':
            trainable_names = {'pooling', 'bn2', 'linear', 'bn3', 'dropout', 'fc'}
        elif freeze_mode == 'last_layer':
            trainable_names = {'layer4', 'eca', 'pooling', 'bn2', 'linear', 'bn3', 'dropout', 'fc'}
        else:
            raise ValueError('freeze_mode 仅支持 head_only 或 last_layer')
        for name, child in model.named_children():
            trainable = name in trainable_names
            self._set_requires_grad(child, trainable)
            if not trainable:
                child.eval()

    def _parse_split_ratio(self, split_ratio):
        if split_ratio is None:
            return 5.0, 5.0
        if isinstance(split_ratio, (tuple, list)) and len(split_ratio) == 2:
            train_weight, test_weight = float(split_ratio[0]), float(split_ratio[1])
        else:
            ratio_text = str(split_ratio).strip().replace('：', ':')
            if ':' in ratio_text:
                train_text, test_text = ratio_text.split(':', 1)
                train_weight, test_weight = float(train_text), float(test_text)
            else:
                train_weight = float(ratio_text)
                test_weight = 1.0
        if train_weight < 0 or test_weight < 0:
            raise ValueError(f'PAM 划分比例必须为非负数：{split_ratio}')
        if train_weight == 0 and test_weight == 0:
            raise ValueError(f'PAM 划分比例不能同时为 0：{split_ratio}')
        return train_weight, test_weight

    def _build_pam_list_files(self, pam_root, pam_class_map, train_output_path, test_output_path, split_ratio='5:5'):
        os.makedirs(os.path.dirname(train_output_path), exist_ok=True)
        os.makedirs(os.path.dirname(test_output_path), exist_ok=True)
        train_weight, test_weight = self._parse_split_ratio(split_ratio)
        train_items, test_items = [], []
        for class_dir, label in pam_class_map.items():
            abs_class_dir = os.path.join(pam_root, class_dir)
            if not os.path.isdir(abs_class_dir):
                logger.warning(f'PAM目录不存在，已跳过：{abs_class_dir}')
                continue
            wavs = []
            for root, _, files in os.walk(abs_class_dir):
                for fname in files:
                    if fname.endswith('.wav') or fname.endswith('.WAV'):
                        wav_path = os.path.join(root, fname).replace('\\', '/')
                        wavs.append(wav_path)
            wavs = sorted(wavs)
            if not wavs:
                logger.warning(f'PAM类别没有可用音频，已跳过：{abs_class_dir}')
                continue
            split_idx = int(round(len(wavs) * train_weight / (train_weight + test_weight)))
            if len(wavs) > 1:
                split_idx = max(1, min(split_idx, len(wavs) - 1))
            else:
                split_idx = 1
            train_wavs = wavs[:split_idx]
            test_wavs = wavs[split_idx:]
            if not test_wavs:
                test_wavs = train_wavs[-1:]
                train_wavs = train_wavs[:-1]
            train_items.extend([(path, label) for path in train_wavs])
            test_items.extend([(path, label) for path in test_wavs])

        with open(train_output_path, 'w', encoding='utf-8') as f_train:
            for wav_path, label in train_items:
                f_train.write(f'{wav_path}\t{label}\n')
        with open(test_output_path, 'w', encoding='utf-8') as f_test:
            for wav_path, label in test_items:
                f_test.write(f'{wav_path}\t{label}\n')
        logger.info(f'PAM训练列表已生成：{train_output_path}，样本数={len(train_items)}，比例={split_ratio}')
        logger.info(f'PAM测试列表已生成：{test_output_path}，样本数={len(test_items)}，比例={split_ratio}')
        return train_output_path, test_output_path

    def _setup_finetune_dataloaders(self, pam_train_list, source_train_list, source_test_list, batch_size):
        self._train_list_override = source_train_list
        self._test_list_override = source_test_list
        self.__setup_dataloader(is_train=True)
        source_train_dataset = self.train_dataset
        source_test_dataset = self.test_dataset

        pam_dataset_args = copy.deepcopy(self.configs.dataset_conf.get('dataset', {}))
        pam_dataset_args.max_duration = pam_dataset_args.get('max_duration', self.configs.dataset_conf.dataset.max_duration)
        pam_dataset_args.sample_rate = pam_dataset_args.get('sample_rate', self.configs.dataset_conf.dataset.sample_rate)
        pam_dataset_args.min_duration = pam_dataset_args.get('min_duration', self.configs.dataset_conf.dataset.min_duration)
        pam_train_dataset = MAClsDataset(data_list_path=pam_train_list,
                                         audio_featurizer=self.audio_featurizer,
                                         aug_conf=self.data_augment_configs,
                                         mode='train',
                                         **pam_dataset_args)

        if batch_size < 2:
            raise ValueError('finetune 模式下 batch_size 必须至少为 2，才能同时容纳源域与 PAM 样本')
        source_bs = max(1, batch_size // 2)
        pam_bs = batch_size - source_bs
        if pam_bs < 1:
            pam_bs = 1
            source_bs = batch_size - pam_bs
        data_loader_args = copy.deepcopy(self.configs.dataset_conf.get('dataLoader', {}))
        data_loader_args.pop('batch_size', None)
        data_loader_args.pop('drop_last', None)
        source_loader = DataLoader(dataset=source_train_dataset,
                                   collate_fn=collate_fn,
                                   sampler=RandomSampler(source_train_dataset),
                                   batch_size=source_bs,
                                   drop_last=True,
                                   **data_loader_args)
        pam_loader = DataLoader(dataset=pam_train_dataset,
                                collate_fn=collate_fn,
                                sampler=RandomSampler(pam_train_dataset),
                                batch_size=pam_bs,
                                drop_last=True,
                                **data_loader_args)
        self.train_loader = source_loader
        self.pam_train_loader = pam_loader
        self.test_dataset = source_test_dataset

    def _next_batch(self, iterator, loader):
        try:
            return next(iterator), iterator
        except StopIteration:
            iterator = iter(loader)
            return next(iterator), iterator

    def _train_epoch_finetune(self, epoch_id, local_rank, writer, nranks=0):
        train_times, accuracies, loss_sum = [], [], []
        start = time.time()
        student = self._get_core_model()
        teacher = self.teacher_model
        student.train()
        self._apply_finetune_freeze()
        teacher.eval()
        source_iter = iter(self.train_loader)
        pam_iter = iter(self.pam_train_loader)
        total_steps = max(len(self.train_loader), len(self.pam_train_loader))
        for batch_id in range(total_steps):
            if self.stop_train:
                break
            source_batch, source_iter = self._next_batch(source_iter, self.train_loader)
            pam_batch, pam_iter = self._next_batch(pam_iter, self.pam_train_loader)
            source_features, source_label, _ = source_batch
            pam_features, pam_label, _ = pam_batch
            if nranks > 1:
                source_features = source_features.to(local_rank)
                source_label = source_label.to(local_rank).long()
                pam_features = pam_features.to(local_rank)
                pam_label = pam_label.to(local_rank).long()
            else:
                source_features = source_features.to(self.device)
                source_label = source_label.to(self.device).long()
                pam_features = pam_features.to(self.device)
                pam_label = pam_label.to(self.device).long()

            with torch.autocast('cuda', enabled=self.configs.train_conf.enable_amp):
                source_student_logits = self.model(source_features)
                pam_student_logits = self.model(pam_features)
                with torch.no_grad():
                    source_teacher_logits = teacher(source_features)
                source_ce = self.ce_loss(source_student_logits, source_label)
                source_kd = self.kd_loss(source_student_logits, source_teacher_logits)
                pam_ce = self.ce_loss(pam_student_logits, pam_label)
                los = source_ce + self.finetune_conf.get('distill_weight', 1.0) * source_kd + pam_ce

            if self.configs.train_conf.enable_amp:
                scaled = self.amp_scaler.scale(los)
                scaled.backward()
            else:
                los.backward()

            if self.configs.train_conf.enable_amp:
                self.amp_scaler.unscale_(self.optimizer)
                self.amp_scaler.step(self.optimizer)
                self.amp_scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad()

            acc = accuracy(source_student_logits, source_label)
            accuracies.append(acc)
            loss_sum.append(los.data.cpu().numpy())
            train_times.append((time.time() - start) * 1000)
            self.train_step += 1

            if batch_id % self.configs.train_conf.log_interval == 0 and local_rank == 0:
                batch_id = batch_id + 1
                train_speed = self.configs.dataset_conf.dataLoader.batch_size / (
                        sum(train_times) / len(train_times) / 1000)
                self.train_eta_sec = (sum(train_times) / len(train_times)) * (self.max_step - self.train_step) / 1000
                eta_str = str(timedelta(seconds=int(self.train_eta_sec)))
                self.train_loss = sum(loss_sum) / len(loss_sum)
                self.train_acc = sum(accuracies) / len(accuracies)
                logger.info(f'Finetune epoch: [{epoch_id}/{self.configs.train_conf.max_epoch}], '
                            f'batch: [{batch_id}/{total_steps}], '
                            f'loss: {self.train_loss:.5f}, accuracy: {self.train_acc:.5f}, '
                            f'learning rate: {self.scheduler.get_last_lr()[0]:>.8f}, '
                            f'speed: {train_speed:.2f} data/sec, eta: {eta_str}')
                writer.add_scalar('Train/Loss', self.train_loss, self.train_log_step)
                writer.add_scalar('Train/Accuracy', self.train_acc, self.train_log_step)
                writer.add_scalar('Train/lr', self.scheduler.get_last_lr()[0], self.train_log_step)
                train_times, accuracies, loss_sum = [], [], []
                self.train_log_step += 1
            start = time.time()
            self.scheduler.step()

    def __train_epoch(self, epoch_id, local_rank, writer, nranks=0):
        """训练一个epoch

        :param epoch_id: 当前epoch
        :param local_rank: 当前显卡id
        :param writer: VisualDL对象
        :param nranks: 所使用显卡的数量
        """
        if self.finetune_conf is not None and self.finetune_conf.get('enable', False):
            return self._train_epoch_finetune(epoch_id, local_rank, writer, nranks)
        train_times, accuracies, loss_sum = [], [], []
        start = time.time()
        for batch_id, (features, label, input_len) in enumerate(self.train_loader):
            if self.stop_train: break
            if nranks > 1:
                features = features.to(local_rank)
                label = label.to(local_rank).long()
            else:
                features = features.to(self.device)
                label = label.to(self.device).long()
            # 执行模型计算，是否开启自动混合精度
            with torch.autocast('cuda', enabled=self.configs.train_conf.enable_amp):
                output = self.model(features)
            # 计算损失值
            los = self.loss(output, label)
            # 是否开启自动混合精度
            if self.configs.train_conf.enable_amp:
                # loss缩放，乘以系数loss_scaling
                scaled = self.amp_scaler.scale(los)
                scaled.backward()
            else:
                los.backward()
            # 是否开启自动混合精度
            if self.configs.train_conf.enable_amp:
                self.amp_scaler.unscale_(self.optimizer)
                self.amp_scaler.step(self.optimizer)
                self.amp_scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad()

            # 计算准确率
            acc = accuracy(output, label)
            accuracies.append(acc)
            loss_sum.append(los.data.cpu().numpy())
            train_times.append((time.time() - start) * 1000)
            self.train_step += 1

            # 多卡训练只使用一个进程打印
            if batch_id % self.configs.train_conf.log_interval == 0 and local_rank == 0:
                batch_id = batch_id + 1
                # 计算每秒训练数据量
                train_speed = self.configs.dataset_conf.dataLoader.batch_size / (
                        sum(train_times) / len(train_times) / 1000)
                # 计算剩余时间
                self.train_eta_sec = (sum(train_times) / len(train_times)) * (self.max_step - self.train_step) / 1000
                eta_str = str(timedelta(seconds=int(self.train_eta_sec)))
                self.train_loss = sum(loss_sum) / len(loss_sum)
                self.train_acc = sum(accuracies) / len(accuracies)
                logger.info(f'Train epoch: [{epoch_id}/{self.configs.train_conf.max_epoch}], '
                            f'batch: [{batch_id}/{len(self.train_loader)}], '
                            f'loss: {self.train_loss:.5f}, accuracy: {self.train_acc:.5f}, '
                            f'learning rate: {self.scheduler.get_last_lr()[0]:>.8f}, '
                            f'speed: {train_speed:.2f} data/sec, eta: {eta_str}')
                writer.add_scalar('Train/Loss', self.train_loss, self.train_log_step)
                writer.add_scalar('Train/Accuracy', self.train_acc, self.train_log_step)
                # 记录学习率
                writer.add_scalar('Train/lr', self.scheduler.get_last_lr()[0], self.train_log_step)
                train_times, accuracies, loss_sum = [], [], []
                self.train_log_step += 1
            start = time.time()
            self.scheduler.step()

    def train(self,
              save_model_path='models/',
              log_dir='log/',
              max_epoch=None,
              resume_model=None,
              pretrained_model=None,
              train_list=None,
              test_list=None,
              finetune_conf=None):
        """
        训练模型
        :param save_model_path: 模型保存的路径
        :param log_dir: 保存VisualDL日志文件的路径
        :param max_epoch: 最大训练轮数，对应配置文件中的train_conf.max_epoch
        :param resume_model: 恢复训练，当为None则不使用预训练模型
        :param pretrained_model: 预训练模型的路径，当为None则不使用预训练模型
        :param train_list: 可选，覆盖配置中的训练列表路径（用于五折等）
        :param test_list: 可选，覆盖配置中的测试列表路径
        :return: 本轮训练的最佳验证准确率 best_acc
        """
        if train_list is not None:
            self._train_list_override = train_list
        if test_list is not None:
            self._test_list_override = test_list
        self.finetune_conf = dict_to_object(finetune_conf) if finetune_conf is not None else None
        # 获取有多少张显卡训练
        nranks = torch.cuda.device_count()
        local_rank = 0
        writer = None
        if local_rank == 0:
            # 日志记录器
            writer = LogWriter(logdir=log_dir)

        if nranks > 1 and self.use_gpu:
            # 初始化NCCL环境
            dist.init_process_group(backend='nccl')
            local_rank = int(os.environ["LOCAL_RANK"])

        # 获取数据
        if self.finetune_conf is not None and self.finetune_conf.get('enable', False):
            source_train_list = self.finetune_conf.get('source_train_list', self.configs.dataset_conf.train_list)
            source_test_list = self.finetune_conf.get('source_test_list', self.configs.dataset_conf.test_list)
            pam_root = self.finetune_conf.get('pam_data_root', 'dataset/PAM')
            pam_class_map = self.finetune_conf.get('pam_class_map', {'ns-2_denoised': 5, 'zwy-5_denoised': 13})
            pam_cache_dir = os.path.join(log_dir, 'pam_lists')
            pam_train_list = self.finetune_conf.get('pam_train_list')
            pam_test_list = self.finetune_conf.get('pam_test_list')
            pam_split_ratio = self.finetune_conf.get('pam_split_ratio', '5:5')
            pam_train_default = os.path.join(pam_cache_dir, 'pam_train_list.txt')
            pam_test_default = os.path.join(pam_cache_dir, 'pam_test_list.txt')
            need_build_pam_lists = (
                pam_train_list is None or not os.path.isfile(pam_train_list) or
                pam_test_list is None or not os.path.isfile(pam_test_list)
            )
            if need_build_pam_lists:
                if pam_train_list is None:
                    pam_train_list = pam_train_default
                if pam_test_list is None:
                    pam_test_list = pam_test_default
                pam_train_list, pam_test_auto = self._build_pam_list_files(
                    pam_root=pam_root,
                    pam_class_map=pam_class_map,
                    train_output_path=pam_train_list,
                    test_output_path=pam_test_list,
                    split_ratio=pam_split_ratio
                )
                if pam_test_list is None:
                    pam_test_list = pam_test_auto
            try:
                self.finetune_conf.pam_train_list = pam_train_list
                self.finetune_conf.pam_test_list = pam_test_list
            except Exception:
                pass
            batch_size = self.finetune_conf.get('batch_size', self.configs.dataset_conf.dataLoader.batch_size)
            self._setup_finetune_dataloaders(pam_train_list=pam_train_list,
                                             source_train_list=source_train_list,
                                             source_test_list=source_test_list,
                                             batch_size=batch_size)
        else:
            self.__setup_dataloader(is_train=True)
        # 获取模型
        self.__setup_model(input_size=self.audio_featurizer.feature_dim, is_train=True)
        if self.finetune_conf is not None and self.finetune_conf.get('enable', False):
            self.kd_loss = DistillationLoss(temperature=self.finetune_conf.get('distill_temperature', 4.0))
        # 加载预训练模型
        self.model = load_pretrained(model=self.model, pretrained_model=pretrained_model, use_gpu=self.use_gpu)
        if self.finetune_conf is not None and self.finetune_conf.get('enable', False):
            teacher_path = self.finetune_conf.get('teacher_model_path', pretrained_model)
            self.teacher_model = build_model(input_size=self.audio_featurizer.feature_dim, configs=self.configs)
            self.teacher_model.to(self.device)
            if teacher_path is not None:
                self.teacher_model = load_pretrained(model=self.teacher_model, pretrained_model=teacher_path,
                                                     use_gpu=self.use_gpu)
            for param in self.teacher_model.parameters():
                param.requires_grad = False
            self.teacher_model.eval()
            self._apply_finetune_freeze()
        # 加载恢复模型
        self.model, self.optimizer, self.amp_scaler, self.scheduler, last_epoch, best_acc = \
            load_checkpoint(configs=self.configs, model=self.model, optimizer=self.optimizer,
                            amp_scaler=self.amp_scaler, scheduler=self.scheduler, step_epoch=len(self.train_loader),
                            save_model_path=save_model_path, resume_model=resume_model)

        # 支持多卡训练
        if nranks > 1 and self.use_gpu:
            self.model.to(local_rank)
            self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[local_rank])
        logger.info('训练数据：{}'.format(len(self.train_dataset)))

        self.train_loss, self.train_acc = None, None
        self.eval_loss, self.eval_acc = None, None
        self.eval_f1, self.eval_recall = None, None
        self.test_log_step, self.train_log_step = 0, 0
        if local_rank == 0:
            writer.add_scalar('Train/lr', self.scheduler.get_last_lr()[0], last_epoch)
        if max_epoch is not None:
            self.configs.train_conf.max_epoch = max_epoch
        if self.finetune_conf is not None and self.finetune_conf.get('enable', False) and self.finetune_conf.get('max_epoch') is not None:
            self.configs.train_conf.max_epoch = self.finetune_conf.get('max_epoch')
        # 最大步数
        steps_per_epoch = max(len(self.train_loader), len(self.pam_train_loader)) if self.finetune_conf is not None and self.finetune_conf.get('enable', False) else len(self.train_loader)
        self.max_step = steps_per_epoch * self.configs.train_conf.max_epoch
        self.train_step = max(last_epoch, 0) * steps_per_epoch
        # 记录每个 epoch 的指标，用于画曲线
        train_loss_history, train_acc_history = [], []
        eval_loss_history, eval_acc_history = [], []
        pam_eval_history = []
        pam_eval_list = None
        pam_eval_mode = 'multiclass'
        if self.finetune_conf is not None and self.finetune_conf.get('enable', False):
            pam_eval_list = self.finetune_conf.get('pam_test_list')
            pam_eval_mode = self.finetune_conf.get('pam_eval_mode', 'multiclass')
        # 开始训练
        for epoch_id in range(last_epoch, self.configs.train_conf.max_epoch):
            if self.stop_train: break
            epoch_id += 1
            start_epoch = time.time()
            # 训练一个epoch
            self.__train_epoch(epoch_id=epoch_id, local_rank=local_rank, writer=writer, nranks=nranks)
            # 多卡训练只使用一个进程执行评估和保存模型
            if local_rank == 0:
                if self.stop_eval: continue
                logger.info('=' * 70)
                self.eval_loss, self.eval_acc, self.eval_f1, self.eval_recall = self.evaluate()
                logger.info('Test epoch: {}, time/epoch: {}, loss: {:.5f}, accuracy: {:.5f}, '
                            'F1-score: {:.5f}, recall: {:.5f}'.format(
                    epoch_id,
                    str(timedelta(seconds=(time.time() - start_epoch))),
                    self.eval_loss, self.eval_acc,
                    self.eval_f1 if self.eval_f1 is not None else -1,
                    self.eval_recall if self.eval_recall is not None else -1))
                logger.info('=' * 70)
                # 记录每个 epoch 的训练/测试指标
                if self.train_loss is not None and self.train_acc is not None:
                    train_loss_history.append(self.train_loss)
                    train_acc_history.append(self.train_acc)
                if self.eval_loss is not None and self.eval_acc is not None:
                    eval_loss_history.append(self.eval_loss)
                    eval_acc_history.append(self.eval_acc)
                writer.add_scalar('Test/Accuracy', self.eval_acc, self.test_log_step)
                writer.add_scalar('Test/F1', self.eval_f1, self.test_log_step)
                writer.add_scalar('Test/Recall', self.eval_recall, self.test_log_step)
                writer.add_scalar('Test/Loss', self.eval_loss, self.test_log_step)
                self.test_log_step += 1
                if pam_eval_list is not None:
                    pam_labels = self._infer_labels_from_list(pam_eval_list)
                    # 根据 pam_eval_mode 决定评估口径：multiclass / binary / both
                    if pam_eval_mode == 'binary':
                        binary_labels = pam_labels if len(pam_labels) == 2 else None
                        pam_loss, pam_acc, pam_f1, pam_recall = self.evaluate(
                            test_list=pam_eval_list,
                            binary_labels=binary_labels
                        )
                        logger.info('PAM epoch (binary): {}, labels: {}, loss: {:.5f}, accuracy: {:.5f}, F1-score: {:.5f}, recall: {:.5f}'.format(
                            epoch_id, binary_labels, pam_loss, pam_acc, pam_f1, pam_recall))
                        pam_eval_history.append({
                            'epoch': epoch_id,
                            'mode': 'binary',
                            'accuracy': pam_acc,
                            'loss': pam_loss,
                            'f1': pam_f1,
                            'recall': pam_recall,
                            'labels': binary_labels,
                        })
                    elif pam_eval_mode == 'both':
                        # multiclass first
                        mc_loss, mc_acc, mc_f1, mc_recall = self.evaluate(test_list=pam_eval_list, binary_labels=None)
                        binary_labels = pam_labels if len(pam_labels) == 2 else None
                        bi_loss, bi_acc, bi_f1, bi_recall = self.evaluate(test_list=pam_eval_list, binary_labels=binary_labels)
                        logger.info('PAM epoch (multiclass): {}, loss: {:.5f}, accuracy: {:.5f}, F1-score: {:.5f}, recall: {:.5f}'.format(
                            epoch_id, mc_loss, mc_acc, mc_f1, mc_recall))
                        logger.info('PAM epoch (binary): {}, labels: {}, loss: {:.5f}, accuracy: {:.5f}, F1-score: {:.5f}, recall: {:.5f}'.format(
                            epoch_id, binary_labels, bi_loss, bi_acc, bi_f1, bi_recall))
                        pam_eval_history.append({
                            'epoch': epoch_id,
                            'mode': 'both',
                            'multiclass': {
                                'accuracy': mc_acc,
                                'loss': mc_loss,
                                'f1': mc_f1,
                                'recall': mc_recall,
                            },
                            'binary': {
                                'labels': binary_labels,
                                'accuracy': bi_acc,
                                'loss': bi_loss,
                                'f1': bi_f1,
                                'recall': bi_recall,
                            },
                        })
                    else:
                        # 默认使用全分类、多类macro统计
                        pam_loss, pam_acc, pam_f1, pam_recall = self.evaluate(test_list=pam_eval_list, binary_labels=None)
                        logger.info('PAM epoch: {}, loss: {:.5f}, accuracy: {:.5f}, F1-score: {:.5f}, recall: {:.5f}'.format(
                            epoch_id, pam_loss, pam_acc, pam_f1, pam_recall))
                        pam_eval_history.append({
                            'epoch': epoch_id,
                            'mode': 'multiclass',
                            'accuracy': pam_acc,
                            'loss': pam_loss,
                            'f1': pam_f1,
                            'recall': pam_recall,
                        })
                self.model.train()
                self._apply_finetune_freeze()
                # # 保存最优模型
                if self.eval_acc >= best_acc:
                    best_acc = self.eval_acc
                    save_checkpoint(configs=self.configs, model=self.model, optimizer=self.optimizer,
                                    amp_scaler=self.amp_scaler, save_model_path=save_model_path, epoch_id=epoch_id,
                                    accuracy=self.eval_acc, best_model=True)
                # 保存模型
                save_checkpoint(configs=self.configs, model=self.model, optimizer=self.optimizer,
                                amp_scaler=self.amp_scaler, save_model_path=save_model_path, epoch_id=epoch_id,
                                accuracy=self.eval_acc)

        # 训练结束后，在 rank0 上画出训练集和测试集的 loss / acc 曲线（同一张图两个子图）
        if local_rank == 0 and len(train_loss_history) > 0 and len(eval_loss_history) > 0:
            os.makedirs(log_dir, exist_ok=True)
            epochs = range(1, len(train_loss_history) + 1)

            plt.figure(figsize=(10, 8))

            # Loss 子图
            plt.subplot(2, 1, 1)
            plt.plot(epochs, train_loss_history, 'b-', label='Train Loss')
            plt.plot(epochs, eval_loss_history, 'r-', label='Test Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Train/Test Loss')
            plt.legend()
            plt.grid(True)

            # Accuracy 子图
            plt.subplot(2, 1, 2)
            plt.plot(epochs, train_acc_history, 'b-', label='Train Accuracy')
            plt.plot(epochs, eval_acc_history, 'r-', label='Test Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.title('Train/Test Accuracy')
            plt.legend()
            plt.grid(True)

            plt.tight_layout()
            plt.savefig(os.path.join(log_dir, 'train_test_curve.png'))
            plt.close()

        if local_rank == 0 and pam_eval_history:
            save_feature_method = self.configs.preprocess_conf.feature_method
            if self.configs.preprocess_conf.get('use_hf_model', False):
                save_feature_method = save_feature_method[:-1] if save_feature_method[-1] == '/' else save_feature_method
                save_feature_method = os.path.basename(save_feature_method)
            best_model_dir = os.path.join(save_model_path,
                                          f'{self.configs.model_conf.model}_{save_feature_method}',
                                          'best_model')
            state_path = os.path.join(best_model_dir, 'model.state')
            if os.path.isfile(state_path):
                try:
                    with open(state_path, 'r', encoding='utf-8') as f:
                        state_data = json.load(f)
                except Exception:
                    state_data = {}
                state_data['test_acc_history'] = [float(item) for item in eval_acc_history]
                state_data['pam_eval_history'] = pam_eval_history
                with open(state_path, 'w', encoding='utf-8') as f:
                    f.write(json.dumps(state_data, indent=4, ensure_ascii=False))

        # 返回当前折的最佳指标，便于五折交叉验证汇总
        # 这里的 best_acc 以验证集准确率为准，F1 / Recall 使用最后一次评估的数值
        if local_rank == 0:
            return float(best_acc), float(self.eval_f1) if self.eval_f1 is not None else None, \
                   float(self.eval_recall) if self.eval_recall is not None else None
        else:
            return None, None, None

    def evaluate(self, resume_model=None, save_matrix_path=None, test_list=None, binary_labels=None):
        """
        评估模型
        :param resume_model: 所使用的模型
        :param save_matrix_path: 保存混合矩阵的路径
        :param test_list: 可选，覆盖评估列表
        :param binary_labels: 可选，长度为2时启用二分类专用统计，取值为原始标签ID列表
        :return: 评估结果
        """
        old_test_override = self._test_list_override
        old_test_loader = self.test_loader
        if test_list is not None:
            self._test_list_override = test_list
            self.test_loader = None
        if self.test_loader is None:
            self.__setup_dataloader()
        if self.model is None:
            self.__setup_model(input_size=self.audio_featurizer.feature_dim)
        if resume_model is not None:
            if os.path.isdir(resume_model):
                resume_model = os.path.join(resume_model, 'model.pth')
            assert os.path.exists(resume_model), f"{resume_model} 模型不存在！"
            model_state_dict = torch.load(resume_model, weights_only=False)
            self.model.load_state_dict(model_state_dict)
            logger.info(f'成功加载模型：{resume_model}')
        self.model.eval()
        if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
            eval_model = self.model.module
        else:
            eval_model = self.model

        losses, preds, labels = [], [], []
        use_binary_eval = binary_labels is not None and len(binary_labels) == 2
        if use_binary_eval:
            binary_labels = [int(binary_labels[0]), int(binary_labels[1])]
        with torch.no_grad():
            for batch_id, (features, label, input_lens) in enumerate(tqdm(self.test_loader, desc='执行评估')):
                if self.stop_eval: break
                features = features.to(self.device)
                label = label.to(self.device).long()
                output = eval_model(features)
                los = self.loss(output, label)
                # 模型预测标签
                label = label.data.cpu().numpy()
                output = output.data.cpu().numpy()
                if use_binary_eval:
                    # 二分类专用：仅在指定两类的logit上做argmax，避免被其他类干扰
                    target_logits = output[:, binary_labels]
                    target_idx = np.argmax(target_logits, axis=1)
                    pred = np.asarray([binary_labels[i] for i in target_idx], dtype=np.int64)
                else:
                    pred = np.argmax(output, axis=1)
                preds.extend(pred.tolist())
                # 真实标签
                labels.extend(label.tolist())
                losses.append(los.data.cpu().numpy())
        loss = float(sum(losses) / len(losses)) if len(losses) > 0 else -1
        if len(labels) > 0:
            labels_np = np.asarray(labels)
            preds_np = np.asarray(preds)
            if use_binary_eval:
                valid_mask = np.isin(labels_np, binary_labels)
                if valid_mask.any():
                    labels_np = labels_np[valid_mask]
                    preds_np = preds_np[valid_mask]
                    neg_label, pos_label = binary_labels[0], binary_labels[1]
                    y_true = (labels_np == pos_label).astype(np.int64)
                    y_pred = (preds_np == pos_label).astype(np.int64)
                    acc = float(np.mean((y_pred == y_true).astype(np.float32)))
                    f1 = float(f1_score(y_true, y_pred, average='binary', zero_division=0.0))
                    rec = float(recall_score(y_true, y_pred, average='binary', zero_division=0.0))
                else:
                    acc, f1, rec = -1.0, -1.0, -1.0
            else:
                acc = float(np.mean((preds_np == labels_np).astype(np.float32)))
                # 多分类指标使用宏平均
                f1 = float(f1_score(labels_np, preds_np, average='macro', zero_division=0.0))
                rec = float(recall_score(labels_np, preds_np, average='macro', zero_division=0.0))
        else:
            acc, f1, rec = -1.0, -1.0, -1.0
        # 保存混合矩阵
        if save_matrix_path is not None:
            try:
                cm = confusion_matrix(labels, preds, labels=list(range(len(self.class_labels))))
                plot_confusion_matrix(cm=cm, save_path=os.path.join(save_matrix_path, f'{int(time.time())}.png'),
                                      class_labels=self.class_labels)
            except Exception as e:
                logger.error(f'保存混淆矩阵失败：{e}')
        # 保存到成员变量，便于训练过程中记录
        self.eval_loss, self.eval_acc = loss, acc
        self.eval_f1, self.eval_recall = f1, rec
        self.model.train()
        if test_list is not None:
            self._test_list_override = old_test_override
            self.test_loader = old_test_loader
        return loss, acc, f1, rec

    def export(self, save_model_path='models/', resume_model='models/EcapaTdnn_Fbank/best_model/'):
        """
        导出预测模型
        :param save_model_path: 模型保存的路径
        :param resume_model: 准备转换的模型路径
        :return:
        """
        self.__setup_model(input_size=self.audio_featurizer.feature_dim)
        # 加载预训练模型
        if os.path.isdir(resume_model):
            resume_model = os.path.join(resume_model, 'model.pth')
        assert os.path.exists(resume_model), f"{resume_model} 模型不存在！"
        model_state_dict = torch.load(resume_model)
        self.model.load_state_dict(model_state_dict)
        logger.info('成功恢复模型参数和优化方法参数：{}'.format(resume_model))
        self.model.eval()
        # 获取静态模型
        infer_model = self.model.export()
        infer_model_path = os.path.join(save_model_path,
                                        f'{self.configs.use_model}_{self.configs.preprocess_conf.feature_method}',
                                        'inference.pth')
        os.makedirs(os.path.dirname(infer_model_path), exist_ok=True)
        torch.jit.save(infer_model, infer_model_path)
        logger.info("预测模型已保存：{}".format(infer_model_path))
