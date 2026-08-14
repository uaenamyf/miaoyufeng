import os
import random


def get_data_list_kfold(audio_path, list_path, n_splits=5, shuffle=True, seed=42):
    """
    五折交叉验证：根据音频根目录生成 n_splits 折的 train/test 列表。
    每折保证同一类别内按折划分，验证集不重叠。
    生成目录结构：list_path/fold0/train_list.txt, test_list.txt, ... , list_path/fold(n_splits-1)/..., list_path/label_list.txt
    """
    if seed is not None:
        random.seed(seed)
    audios = sorted(
        [
            d for d in os.listdir(audio_path)
            if os.path.isdir(os.path.join(audio_path, d))
        ]
    )
    os.makedirs(list_path, exist_ok=True)
    f_label = open(os.path.join(list_path, 'label_list.txt'), 'w', encoding='utf-8')
    for i, cls_name in enumerate(audios):
        f_label.write(f'{cls_name}\n')
    f_label.close()

    # 按类别收集所有 wav，并做 K 折划分（同一类别内分折）
    class_sounds = {}
    for i, cls_name in enumerate(audios):
        cls_dir = os.path.join(audio_path, cls_name)
        all_sounds = []
        for root, _, files in os.walk(cls_dir):
            for fname in files:
                if fname.endswith('.wav') or fname.endswith('.WAV'):
                    sound_path = os.path.join(root, fname).replace('\\', '/')
                    all_sounds.append(sound_path)
        if not all_sounds:
            print(f"Class {cls_name} ({i + 1}/{len(audios)}) has no valid wav files, skipped.")
            continue
        if shuffle:
            random.shuffle(all_sounds)
        class_sounds[i] = all_sounds

    # 为每一折生成 train_list / test_list
    for fold in range(n_splits):
        fold_dir = os.path.join(list_path, f'fold{fold}')
        os.makedirs(fold_dir, exist_ok=True)
        f_train = open(os.path.join(fold_dir, 'train_list.txt'), 'w', encoding='utf-8')
        f_test = open(os.path.join(fold_dir, 'test_list.txt'), 'w', encoding='utf-8')
        for label_idx, sounds in class_sounds.items():
            n = len(sounds)
            # 将当前类别样本尽量均分成 n_splits 份，第 fold 份作为测试集（每份数量最多相差 1）
            fold_size_base = n // n_splits
            remainder = n % n_splits
            fold_sizes = [fold_size_base + (1 if i < remainder else 0) for i in range(n_splits)]
            start = sum(fold_sizes[:fold])
            end = start + fold_sizes[fold]
            test_sounds = sounds[start:end]
            train_sounds = sounds[:start] + sounds[end:]
            for path in test_sounds:
                f_test.write(f'{path}\t{label_idx}\n')
            for path in train_sounds:
                f_train.write(f'{path}\t{label_idx}\n')
        f_train.close()
        f_test.close()
        n_train = sum(1 for _ in open(os.path.join(fold_dir, 'train_list.txt')))
        n_test = sum(1 for _ in open(os.path.join(fold_dir, 'test_list.txt')))
        print(f"Fold {fold}: train={n_train}, test={n_test}")
    print(f"五折交叉验证数据列表已生成: {list_path}, n_splits={n_splits}")


# 生成数据列表（按照 8:2 划分训练集和测试集），并在“按声音类型划分之后”对同一类型内部做随机化
def get_data_list(audio_path, list_path):
    """
    根据给定的音频根目录生成 train/test/label 三个列表文件。
    约定：
    - 第一级子目录名作为“声音类型/类别”，例如 audio_path/狗叫、audio_path/猫叫。
    - 无论类别目录下是直接放 wav，还是多级子目录（A/B/C/...），都会递归收集该类别下的所有 wav 文件；
      然后在“同一个类别内部”做 8:2 的随机划分。
    这样可以保证：
    - 标签顺序稳定（按类别目录名排序）；
    - 同一类别内部的样本划分是随机的，而不是依赖文件名或子目录结构。
    """
    # 只保留一级子目录（类别），并排序，保证标签顺序稳定
    audios = sorted(
        [
            d for d in os.listdir(audio_path)
            if os.path.isdir(os.path.join(audio_path, d))
        ]
    )

    os.makedirs(list_path, exist_ok=True)
    f_train = open(os.path.join(list_path, 'train_list.txt'), 'w', encoding='utf-8')
    f_test = open(os.path.join(list_path, 'test_list.txt'), 'w', encoding='utf-8')
    f_label = open(os.path.join(list_path, 'label_list.txt'), 'w', encoding='utf-8')

    for i, cls_name in enumerate(audios):
        # 写入标签名（类别名），保持标签索引与类别目录名的排序一致
        f_label.write(f'{cls_name}\n')
        cls_dir = os.path.join(audio_path, cls_name)

        # 递归收集当前类别目录下所有 wav 文件路径（支持多级子目录）
        all_sounds = []
        for root, _, files in os.walk(cls_dir):
            for fname in files:
                if fname.endswith('.wav') or fname.endswith('.WAV'):
                    sound_path = os.path.join(root, fname).replace('\\', '/')
                    all_sounds.append(sound_path)

        # 如果当前类别没有任何音频，直接跳过
        if not all_sounds:
            print(f"Class {cls_name} ({i + 1}/{len(audios)}) has no valid wav files, skipped.")
            continue

        # 对同一类别内部的所有样本做随机打乱，然后再按 8:2 划分 train/test
        random.shuffle(all_sounds)
        test_size = max(1, int(round(len(all_sounds) * 0.2)))
        test_sounds = all_sounds[:test_size]
        train_sounds = all_sounds[test_size:]

        for sound_path in test_sounds:
            f_test.write(f'{sound_path}\t{i}\n')

        for sound_path in train_sounds:
            f_train.write(f'{sound_path}\t{i}\n')

        print(f"Class {cls_name} ({i + 1}/{len(audios)}) done. total={len(all_sounds)}, "
              f"test={len(test_sounds)}, train={len(train_sounds)}")

    f_label.close()
    f_test.close()
    f_train.close()


def create_list_from_metadata(audio_path, metadata_path, list_path):
    f_train = open(os.path.join(list_path, 'train_list.txt'), 'w', encoding='utf-8')
    f_test = open(os.path.join(list_path, 'test_list.txt'), 'w', encoding='utf-8')
    f_label = open(os.path.join(list_path, 'label_list.txt'), 'w', encoding='utf-8')

    with open(metadata_path) as f:
        lines = f.readlines()

    labels = {}
    class_sounds = {}

    for i, line in enumerate(lines):
        if i == 0:
            continue
        data = line.replace('\n', '').split(',')
        class_id = int(data[6])
        labels[class_id] = data[-1]
        sound_path = os.path.join(audio_path, f'fold{data[5]}', data[0]).replace('\\', '/')
        class_sounds.setdefault(class_id, []).append(sound_path)

    for class_id in sorted(class_sounds.keys()):
        sounds = class_sounds[class_id]
        # 按类别内 8:2 拆分，至少保留 1 条作测试
        test_size = max(1, int(round(len(sounds) * 0.2))) if sounds else 0
        test_sounds = sounds[:test_size]
        train_sounds = sounds[test_size:]

        for sound_path in test_sounds:
            f_test.write(f'{sound_path}\t{class_id}\n')
        for sound_path in train_sounds:
            f_train.write(f'{sound_path}\t{class_id}\n')

    for i in range(len(labels)):
        f_label.write(f'{labels[i]}\n')
    f_label.close()
    f_test.close()
    f_train.close()


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='生成训练/测试列表（支持单次划分或五折交叉验证）')
    p.add_argument('--audio_path', type=str, default='dataset/audio', help='音频根目录')
    p.add_argument('--list_path', type=str, default='dataset/audio', help='列表输出目录')
    p.add_argument('--kfold', type=int, default=5, help='0 表示 8:2 单次划分，5 表示五折交叉验证')
    p.add_argument('--seed', type=int, default=42, help='随机种子（仅 kfold 时有效）')
    args = p.parse_args()

    print(f"音频路径: {args.audio_path}")
    print(f"数据列表保存路径: {args.list_path}")
    if args.kfold > 0:
        print(f"开始生成 {args.kfold} 折交叉验证数据列表...")
        get_data_list_kfold(args.audio_path, args.list_path, n_splits=args.kfold, seed=args.seed)
    else:
        print("开始生成数据列表（8:2 划分）...")
        get_data_list(args.audio_path, args.list_path)
    print("数据列表生成完成！")
