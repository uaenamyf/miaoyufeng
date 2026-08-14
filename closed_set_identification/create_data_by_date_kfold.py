# -*- coding: utf-8 -*-
"""
按采集日期(YYYYMMDD)做五折交叉验证 —— 天隔离 + 分层抽样。

核心方法：
- 每个类别独立处理（分层）
- 按日期分组，将"天"分配到各折作为测试
- 使用贪心负载均衡算法：大的日期优先分配给当前测试样本最少的折
- 单一日期类别（hs, ds-3）：全部放入训练集，无法做天隔离测试
- 保证同一折内训练集和测试集日期不重叠

输出：
  {list_path}/fold{k}/train_list.txt
  {list_path}/fold{k}/test_list.txt
  {list_path}/label_list.txt
"""
import argparse
import collections
import os
import random
import re

RE_DATE_SEP = re.compile(r'(?<!\d)(\d{4})[-_.](\d{1,2})[-_.](\d{1,2})(?!\d)')
RE_LEAD = re.compile(r'^(\d{6,14})')
RE_ANY = re.compile(r'(\d{6,14})')


def parse_compact_date(s):
    if len(s) == 6:
        yy, mo, dd = int(s[:2]), int(s[2:4]), int(s[4:6])
        if 1 <= mo <= 12 and 1 <= dd <= 31:
            return f'{2000 + yy:04d}{mo:02d}{dd:02d}'
        return None
    if len(s) < 8:
        return None
    y = int(s[:4])
    if not (2000 <= y <= 2030):
        return None
    rest = s[4:]
    if len(rest) >= 4:
        mo, dd = int(rest[:2]), int(rest[2:4])
        if 1 <= mo <= 12 and 1 <= dd <= 31:
            return f'{s[:4]}{mo:02d}{dd:02d}'
    if len(rest) >= 3:
        mo, dd = int(rest[:1]), int(rest[1:3])
        if 1 <= mo <= 12 and 1 <= dd <= 31:
            return f'{s[:4]}{mo:02d}{dd:02d}'
    return None


def extract_date(fname):
    m = RE_DATE_SEP.search(fname)
    if m:
        y, mo, d = m.groups()
        y_int = int(y)
        if 2000 <= y_int <= 2030 and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            return f'{y}{int(mo):02d}{int(d):02d}'
    m = RE_LEAD.match(fname)
    if m:
        d = parse_compact_date(m.group(1))
        if d:
            return d
    for m in RE_ANY.finditer(fname):
        d = parse_compact_date(m.group(1))
        if d:
            return d
    return None


def assign_dates_to_folds_greedy(day_file_counts, n_splits, rng):
    """
    贪心负载均衡：将日期分配到各折作为测试集。
    day_file_counts: [(date, n_samples), ...]（已按样本数降序）
    返回: {date: fold_index}
    """
    items = list(day_file_counts)
    rng.shuffle(items)
    items.sort(key=lambda x: -x[1])

    fold_test_sizes = [0] * n_splits
    assignment = {}

    for date, count in items:
        best_fold = min(range(n_splits), key=lambda k: fold_test_sizes[k])
        assignment[date] = best_fold
        fold_test_sizes[best_fold] += count

    return assignment, fold_test_sizes


def main():
    parser = argparse.ArgumentParser(description='按采集日期做五折交叉验证（天隔离+分层抽样）')
    parser.add_argument('--audio_path', type=str, default='dataset/audio', help='音频根目录')
    parser.add_argument('--list_path', type=str, default='dataset/fold', help='列表输出目录')
    parser.add_argument('--n_splits', type=int, default=5, help='折数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    os.makedirs(args.list_path, exist_ok=True)
    audios = sorted(d for d in os.listdir(args.audio_path)
                    if os.path.isdir(os.path.join(args.audio_path, d)))

    # 写入标签列表
    with open(os.path.join(args.list_path, 'label_list.txt'), 'w', encoding='utf-8') as f:
        for cls in audios:
            f.write(f'{cls}\n')

    rng = random.Random(args.seed)

    fold_data = [{'train': [], 'test': []} for _ in range(args.n_splits)]
    class_stats = []

    for cls_idx, cls in enumerate(audios):
        cls_dir = os.path.join(args.audio_path, cls)

        day_files = collections.defaultdict(list)
        no_date_files = []
        for root, _, files in os.walk(cls_dir):
            for fname in files:
                if not (fname.endswith('.wav') or fname.endswith('.WAV')):
                    continue
                path = os.path.join(root, fname).replace('\\', '/')
                d = extract_date(fname)
                if d is None:
                    no_date_files.append(path)
                else:
                    day_files[d].append(path)

        n_total = sum(len(v) for v in day_files.values()) + len(no_date_files)
        n_days = len(day_files)

        # 无日期文件 → 所有折的训练集
        for path in no_date_files:
            for k in range(args.n_splits):
                fold_data[k]['train'].append((path, cls_idx))

        if n_days <= 1:
            # 只有0或1天：无法做天隔离，全部入训练集
            for d, files in day_files.items():
                for path in files:
                    for k in range(args.n_splits):
                        fold_data[k]['train'].append((path, cls_idx))
            test_counts = [0] * args.n_splits
            class_stats.append((cls, n_total, n_days, test_counts, len(no_date_files), '全部入训练'))
            continue

        # 贪心负载均衡
        day_file_counts = [(d, len(files)) for d, files in day_files.items()]
        assignment, fold_test_sizes = assign_dates_to_folds_greedy(day_file_counts, args.n_splits, rng)

        test_counts = [0] * args.n_splits
        for d, files in day_files.items():
            test_k = assignment[d]
            for path in files:
                for k in range(args.n_splits):
                    if k == test_k:
                        fold_data[k]['test'].append((path, cls_idx))
                        test_counts[k] += 1
                    else:
                        fold_data[k]['train'].append((path, cls_idx))

        class_stats.append((cls, n_total, n_days, test_counts, len(no_date_files), ''))

    # 写入文件
    print(f'生成 {args.n_splits} 折交叉验证数据列表（天隔离 + 贪心负载均衡）')
    print('=' * 130)
    header = f'{"类别":<14}{"总样本":>8}{"总天数":>8}'
    for k in range(args.n_splits):
        header += f'{"测试折"+str(k):>10}'
    header += f'{"测试%":>8}{"备注":>20}'
    print(header)
    print('-' * 130)

    for cls, n_total, n_days, test_counts, n_nodate, note in class_stats:
        line = f'{cls:<14}{n_total:>8}{n_days:>8}'
        for tc in test_counts:
            line += f'{tc:>10}'
        test_total = sum(test_counts)
        pct = f'{test_total / n_total * 100:.1f}%' if n_total > 0 else '-'
        line += f'{pct:>8}{note:>20}'
        print(line)

    print('-' * 130)

    fold_stats = []
    for k in range(args.n_splits):
        fold_dir = os.path.join(args.list_path, f'fold{k}')
        os.makedirs(fold_dir, exist_ok=True)

        fold_data[k]['train'].sort(key=lambda x: (x[1], x[0]))
        with open(os.path.join(fold_dir, 'train_list.txt'), 'w', encoding='utf-8') as f:
            for path, label in fold_data[k]['train']:
                f.write(f'{path}\t{label}\n')

        fold_data[k]['test'].sort(key=lambda x: (x[1], x[0]))
        with open(os.path.join(fold_dir, 'test_list.txt'), 'w', encoding='utf-8') as f:
            for path, label in fold_data[k]['test']:
                f.write(f'{path}\t{label}\n')

        n_train = len(fold_data[k]['train'])
        n_test = len(fold_data[k]['test'])
        ratio = n_test / (n_train + n_test) * 100
        fold_stats.append((k, n_train, n_test, ratio))
        print(f'Fold {k}: train={n_train:>6}, test={n_test:>6}, test_ratio={ratio:.1f}%')

    # 验证日期隔离
    print()
    print('验证日期隔离（训练/测试日期零重叠检查）...')
    all_ok = True
    for k in range(args.n_splits):
        cls_train_dates = collections.defaultdict(set)
        cls_test_dates = collections.defaultdict(set)
        for path, lab in fold_data[k]['train']:
            cls = path.split('/')[2]
            d = extract_date(path.split('/')[-1])
            if d:
                cls_train_dates[cls].add(d)
        for path, lab in fold_data[k]['test']:
            cls = path.split('/')[2]
            d = extract_date(path.split('/')[-1])
            if d:
                cls_test_dates[cls].add(d)
        for cls in sorted(set(cls_train_dates) | set(cls_test_dates)):
            overlap = cls_train_dates[cls] & cls_test_dates[cls]
            if overlap:
                print(f'  !! Fold {k}, {cls}: 日期交叉 {sorted(overlap)}')
                all_ok = False
    if all_ok:
        print('  ✓ 所有折训练/测试日期零重叠')

    print('=' * 130)
    print(f'数据列表已生成: {args.list_path}（fold0~fold{args.n_splits-1}）')


if __name__ == '__main__':
    main()