import argparse
import functools
import os
import yaml

from macls.trainer import MAClsTrainer
from macls.utils.utils import add_arguments, print_arguments

parser = argparse.ArgumentParser(description=__doc__)
add_arg = functools.partial(add_arguments, argparser=parser)
add_arg('configs',          str,    'configs/resnet_50_SE_ECA.yml',        '配置文件')
add_arg('save_dir',         str,    'dataset/features',         '保存特征的路径')
add_arg('max_duration',     int,    3,                          '提取特征的最大时长，避免过长显存不足，单位秒')
add_arg('cv_folds',         int,    5,      '五折交叉验证：设为 5 时依次提取每折的 train/test 特征，0 表示单次划分')
add_arg('list_path',        str,    'dataset/fold',     '数据列表根目录（cv_folds>0 时可选，不填则从配置 dataset_conf.train_list 推导）')
add_arg('overwrites',       str,    None,               '覆盖配置文件中的参数，比如"dataset_conf.train_list=xxx"，多个用逗号隔开')
add_arg('feat_type',        str,    None,               '特征类型后缀（如 mel/fbank/mfcc），生成 *_features_{feat_type}.txt 列表')
args = parser.parse_args()
print_arguments(args=args)

def _get_list_base_path(configs_path):
    """从配置文件得到数据列表根目录（与 train.py 一致）。"""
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

trainer = MAClsTrainer(configs=args.configs, overwrites=args.overwrites)

if args.cv_folds > 0:
    list_base = args.list_path or _get_list_base_path(args.configs)
    if not list_base:
        raise ValueError('五折模式下请指定 --list_path，或确保配置中 dataset_conf.train_list 已设置')
    for fold in range(args.cv_folds):
        fold_dir = os.path.join(list_base, f'fold{fold}')
        train_list = os.path.join(fold_dir, 'train_list.txt')
        test_list = os.path.join(fold_dir, 'test_list.txt')
        if not os.path.isfile(train_list) or not os.path.isfile(test_list):
            raise FileNotFoundError(f'未找到第 {fold} 折列表: {train_list} 或 {test_list}。请先运行 create_data.py --kfold {args.cv_folds}')
        save_dir_fold = os.path.join(args.save_dir, f'fold{fold}')
        print(f'===== 第 {fold + 1}/{args.cv_folds} 折 特征提取 =====')
        trainer.extract_features(
            save_dir=save_dir_fold,
            max_duration=args.max_duration,
            train_list=train_list,
            test_list=test_list,
            feat_type=args.feat_type
        )
    print(f'五折特征提取完成，特征保存在 {args.save_dir}/fold0 ~ fold{args.cv_folds - 1}')
else:
    trainer.extract_features(save_dir=args.save_dir, max_duration=args.max_duration, feat_type=args.feat_type)
