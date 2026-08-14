import argparse
import functools
import os
import yaml
import numpy as np

from macls.trainer import MAClsTrainer
from macls.utils.utils import add_arguments, print_arguments

parser = argparse.ArgumentParser(description=__doc__)
add_arg = functools.partial(add_arguments, argparser=parser)
add_arg('configs',              str,    'configs/resnet_50_SE_ECA.yml',        '配置文件')
add_arg('data_augment_configs', str,    'configs/augmentation.yml', '数据增强配置文件')
add_arg("local_rank",           int,    0,                          '多卡训练需要的参数')
add_arg("use_gpu",              bool,   True,                       '是否使用GPU训练')
add_arg('save_model_path',      str,    'models/',                  '模型保存的路径')
add_arg('log_dir',              str,    'log/',                     '保存VisualDL日志文件的路径')
add_arg('resume_model',         str,    None,                       '恢复训练，当为None则不使用预训练模型')
add_arg('pretrained_model',     str,    'models/resnet_50_SE_ECA/Mel/fold4/resnet_50_SE_ECA_MelSpectrogram/best_model/model.pth',                       '预训练模型的路径，当为None则不使用预训练模型')
add_arg('overwrites',           str,    None,    '覆盖配置文件中的参数，比如"train_conf.max_epoch=100"，多个用逗号隔开')
add_arg('n_folds',              int,    0,      '0=单次划分，5=五折交叉验证，循环训练五折并自动汇总结果')
add_arg('use_features',         bool,   False,   '是否使用已提取的 npy 特征列表（*_features.txt）；False 则使用原始音频列表')
add_arg('list_path',            str,    'dataset/fold',     '数据列表根目录；为空时从配置 dataset_conf.train_list 推断')
add_arg('finetune_pam',         bool,   True,   '是否启用 PAM 两类受控微调')
add_arg('teacher_model_path',    str,    'models/resnet_50_SE_ECA/Mel/fold4/resnet_50_SE_ECA_MelSpectrogram/best_model/model.pth', 'PAM 微调使用的教师模型路径')
add_arg('pam_data_root',         str,    'dataset/PAM', 'PAM 数据根目录')
add_arg('replay_ratio',          float,  0.5,     '每个 batch 中原始训练数据占比，至少 0.5')
add_arg('pam_split_ratio',       str,    '4:6',    'PAM 训练/测试划分比例，例如 5:5 或 2:8')
add_arg('distill_temperature',   float,  4.0,     '知识蒸馏温度')
add_arg('distill_weight',        float,  1.0,     '蒸馏损失权重')
add_arg('freeze_mode',           str,    'head_only', '冻结策略：head_only 或 last_layer')
add_arg('pam_test_list',         str,    None,    'PAM 评估列表，可选')
add_arg('pam_eval_mode',         str,    'multiclass', 'PAM评估口径：multiclass（全分类）/ binary（二分类）/ both（同时输出）')
add_arg('finetune_max_epoch',    int,    None,    'PAM 微调轮数，默认沿用配置中的 max_epoch')
args = parser.parse_args()
print_arguments(args=args)

def _get_list_base_path(configs_path, list_path_arg=''):
    """返回数据列表根目录：优先 list_path 参数，否则从配置 train_list 推断。"""
    if list_path_arg:
        return os.path.abspath(list_path_arg)
    if not os.path.isfile(configs_path):
        configs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), configs_path)
    with open(configs_path, 'r', encoding='utf-8') as f:
        cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
    train_list = cfg.get('dataset_conf', {}).get('train_list', '')
    base = os.path.dirname(train_list)
    if base and not os.path.isabs(train_list):
        config_dir = os.path.dirname(os.path.abspath(configs_path))
        base = os.path.normpath(os.path.join(config_dir, base))
    return base

if args.n_folds > 0:
    if args.finetune_pam:
        raise ValueError('PAM 微调模式暂不支持五折交叉验证，请使用单次训练模式。')
    # 五折交叉验证：循环训练每一折，并汇总五折结果
    list_base = _get_list_base_path(args.configs, args.list_path)
    if not list_base:
        raise ValueError('未找到数据列表根目录，请设置 --list_path 或配置 dataset_conf.train_list 所在目录。')
    train_name = 'train_list_features.txt' if args.use_features else 'train_list.txt'
    test_name = 'test_list_features.txt' if args.use_features else 'test_list.txt'
    fold_accs, fold_f1s, fold_recs = [], [], []
    for k in range(args.n_folds):
        fold_train = os.path.join(list_base, f'fold{k}', train_name)
        fold_test = os.path.join(list_base, f'fold{k}', test_name)
        if not os.path.isfile(fold_train) or not os.path.isfile(fold_test):
            hint = ' 并运行 extract_features --n_folds %d' % args.n_folds if args.use_features else ''
            raise FileNotFoundError(f'未找到第 {k} 折列表: {fold_train} 或 {fold_test}。请先运行 create_data.py --kfold %d 生成。%s' % (args.n_folds, hint))
        overwrites_fold = f'dataset_conf.train_list={fold_train},dataset_conf.test_list={fold_test}'
        if args.overwrites:
            overwrites_fold = args.overwrites + ',' + overwrites_fold
        save_path = os.path.join(args.save_model_path.rstrip('/'), f'fold{k}')
        log_path = os.path.join(args.log_dir.rstrip('/'), f'fold{k}')
        print(f'===== 第 {k + 1}/{args.n_folds} 折 训练 =====')
        trainer = MAClsTrainer(configs=args.configs,
                               use_gpu=args.use_gpu,
                               data_augment_configs=args.data_augment_configs,
                               overwrites=overwrites_fold)
        best_acc, best_f1, best_rec = trainer.train(save_model_path=save_path,
                                                    log_dir=log_path,
                                                    resume_model=None,
                                                    pretrained_model=args.pretrained_model)
        if best_acc is not None:
            fold_accs.append(best_acc)
            fold_f1s.append(best_f1)
            fold_recs.append(best_rec)
            print(f'[交叉验证] Fold {k} 最佳: acc={best_acc:.4f}, F1={best_f1:.4f}, recall={best_rec:.4f}')
    if fold_accs:
        fold_accs = np.array(fold_accs)
        fold_f1s = np.array(fold_f1s)
        fold_recs = np.array(fold_recs)
        mean_acc = float(np.mean(fold_accs))
        mean_f1 = float(np.mean(fold_f1s))
        mean_rec = float(np.mean(fold_recs))
        print('=' * 60)
        print(f'五折交叉平均指标: acc={mean_acc:.4f}, F1={mean_f1:.4f}, recall={mean_rec:.4f}')
        print(f'各折 acc: {[round(a, 4) for a in fold_accs.tolist()]}')
        print(f'各折 F1: {[round(a, 4) for a in fold_f1s.tolist()]}')
        print(f'各折 recall: {[round(a, 4) for a in fold_recs.tolist()]}')
        print('=' * 60)
else:
    # 单次训练
    overwrites = args.overwrites
    finetune_conf = None
    if args.use_features:
        if not os.path.isfile(args.configs):
            config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.configs)
        else:
            config_path = args.configs
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        train_list = cfg.get('dataset_conf', {}).get('train_list', '')
        test_list = cfg.get('dataset_conf', {}).get('test_list', '')
        if train_list and test_list:
            # 使用与 extract_features 一致的命名：xxx.txt -> xxx_features.txt（路径相对项目根）
            train_feat = train_list.replace('.txt', '_features.txt')
            test_feat = test_list.replace('.txt', '_features.txt')
            if os.path.isfile(train_feat) and os.path.isfile(test_feat):
                feat_overwrites = f'dataset_conf.train_list={train_feat},dataset_conf.test_list={test_feat}'
                overwrites = f'{feat_overwrites},{overwrites}' if overwrites else feat_overwrites
            else:
                print(f'未找到特征列表 {train_feat} 或 {test_feat}，将使用配置中的音频列表。请先运行 extract_features。')
    if args.finetune_pam:
        if args.pretrained_model == 'models/Resnet_101_ECA/Mel/fold3/resnet_101_ECA_MelSpectrogram/best_model/model.pth':
            args.pretrained_model = args.teacher_model_path
        pam_list_dir = os.path.join(args.log_dir.rstrip('/'), 'pam_lists')
        ratio_tag = args.pam_split_ratio.replace(':', '_').replace('：', '_').replace(' ', '')
        pam_train_list = os.path.join(pam_list_dir, f'pam_train_list_{ratio_tag}.txt')
        pam_test_list = args.pam_test_list or os.path.join(pam_list_dir, f'pam_test_list_{ratio_tag}.txt')
        finetune_conf = {
            'enable': True,
            'teacher_model_path': args.teacher_model_path,
            'pam_data_root': args.pam_data_root,
            'pam_train_list': pam_train_list,
            'pam_test_list': pam_test_list,
            'pam_eval_mode': args.pam_eval_mode,
            'pam_split_ratio': args.pam_split_ratio,
            'replay_ratio': args.replay_ratio,
            'distill_temperature': args.distill_temperature,
            'distill_weight': args.distill_weight,
            'freeze_mode': args.freeze_mode,
            'max_epoch': args.finetune_max_epoch,
        }
    trainer = MAClsTrainer(configs=args.configs,
                           use_gpu=args.use_gpu,
                           data_augment_configs=args.data_augment_configs,
                           overwrites=overwrites)
    trainer.train(save_model_path=args.save_model_path,
                  log_dir=args.log_dir,
                  resume_model=args.resume_model,
                  pretrained_model=args.pretrained_model,
                  finetune_conf=finetune_conf)
