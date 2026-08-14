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
add_arg('pretrained_model',     str,    None,                       '预训练模型的路径，当为None则不使用预训练模型')
add_arg('overwrites',           str,    None,    '覆盖配置文件中的参数，比如"train_conf.max_epoch=100"，多个用逗号隔开')
add_arg('n_folds',              int,    5,      '0=单次划分，5=五折交叉验证，循环训练五折并自动汇总结果')
add_arg('use_features',         bool,   True,   '是否使用已提取的 npy 特征列表（*_features.txt）；False 则使用原始音频列表')
add_arg('list_path',            str,    'dataset/fold',     '数据列表根目录；为空时从配置 dataset_conf.train_list 推断')
add_arg('feat_type',            str,    None,   '特征类型后缀（如 mel/fbank/mfcc），use_features=True 时查找 *_features_{feat_type}.txt')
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
    # 五折交叉验证：循环训练每一折，并汇总五折结果
    list_base = _get_list_base_path(args.configs, args.list_path)
    if not list_base:
        raise ValueError('未找到数据列表根目录，请设置 --list_path 或配置 dataset_conf.train_list 所在目录。')
    feat_suffix = f'_features_{args.feat_type}.txt' if args.use_features and args.feat_type else '_features.txt' if args.use_features else '.txt'
    train_name = f'train_list{feat_suffix}'
    test_name = f'test_list{feat_suffix}'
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
    if args.use_features:
        if not os.path.isfile(args.configs):
            config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.configs)
        else:
            config_path = args.configs
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        # 优先使用 --list_path 指定的列表目录（如按日期划分实验的 date_split/lists）
        if args.list_path:
            train_list = os.path.join(args.list_path, 'train_list.txt')
            test_list = os.path.join(args.list_path, 'test_list.txt')
        else:
            train_list = cfg.get('dataset_conf', {}).get('train_list', '')
            test_list = cfg.get('dataset_conf', {}).get('test_list', '')
        if train_list and test_list:
            suffix = f'_features_{args.feat_type}.txt' if args.feat_type else '_features.txt'
            train_feat = train_list.replace('.txt', suffix)
            test_feat = test_list.replace('.txt', suffix)
            if os.path.isfile(train_feat) and os.path.isfile(test_feat):
                feat_overwrites = f'dataset_conf.train_list={train_feat},dataset_conf.test_list={test_feat}'
                overwrites = f'{feat_overwrites},{overwrites}' if overwrites else feat_overwrites
            else:
                print(f'未找到特征列表 {train_feat} 或 {test_feat}，将使用配置中的音频列表。请先运行 extract_features。')
    trainer = MAClsTrainer(configs=args.configs,
                           use_gpu=args.use_gpu,
                           data_augment_configs=args.data_augment_configs,
                           overwrites=overwrites)
    trainer.train(save_model_path=args.save_model_path,
                  log_dir=args.log_dir,
                  resume_model=args.resume_model,
                  pretrained_model=args.pretrained_model)
