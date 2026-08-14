#!/usr/bin/env python3
"""
提取 raw 版 PAM 生物 embedding（用于原型可视化改用 raw 音频）
=============================================================
- 列表：experiments/eos_pam_prototype/lists_raw/unknown_pam_raw.txt
  （dataset/features_eos/pam_raw/{ns-2,zwy-5}/*.npy，label 12）
- 模型：experiments/eos_pam/kfold_cv/pam/fold_{fi}/eos_model.pth（NUM_CLASS=12）
- 输出：experiments/eos_pam_prototype/fold_{fi}/pam_bio_emb_raw.npz
  （env 噪声 pam_env_emb.npz 已存在，PAM_noise_main 本身就是原始 mp3，无需重提）

用法：python extract_pam_raw_emb.py --fold 0 --device 2
"""
import os, sys, argparse
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

import torch, yaml
from torch.utils.data import DataLoader

from macls.data_utils.collate_fn import collate_fn
from macls.data_utils.featurizer import AudioFeaturizer
from macls.data_utils.reader import MAClsDataset
from macls.models import build_model
from macls.utils.utils import dict_to_object

CFG_PATH = "configs/resnet_50_SE_ECA_12class.yml"
SRC_BASE = "experiments/eos_pam/kfold_cv/pam"
DST_BASE = "experiments/eos_pam_prototype"

RAW_LIST = os.path.join(DST_BASE, "lists_raw", "unknown_pam_raw.txt")
NUM_CLASS = 12
BS = 64


def mk_loader(path, af, cf):
    """返回 (dataloader, 排序后的文件路径列表)"""
    ds = MAClsDataset(data_list_path=path, audio_featurizer=af,
                      mode='eval', **cf.dataset_conf.get('dataset', {}))
    # eval 模式下 ds.lines 已被 sort_list 按长度排序，与 dataloader 输出顺序一致
    sorted_paths = [l.split('\t')[0] for l in ds.lines]
    return DataLoader(dataset=ds, collate_fn=collate_fn, batch_size=BS,
                      shuffle=False, drop_last=False, num_workers=4), sorted_paths


def mk_model(dev):
    with open(CFG_PATH) as f:
        cf = dict_to_object(yaml.load(f.read(), Loader=yaml.FullLoader))
    cf.model_conf.model_args.num_class = NUM_CLASS
    af = AudioFeaturizer(feature_method=cf.preprocess_conf.feature_method,
                         use_hf_model=cf.preprocess_conf.get('use_hf_model', False),
                         method_args=cf.preprocess_conf.get('method_args', {}))
    m = build_model(input_size=af.feature_dim, configs=cf)
    m.to(dev)
    return m, cf, af


def extract_embeddings(model, dev, loader):
    embeddings, labels = [], []
    model.eval()
    hook_output = {}

    def hook_fn(module, input, output):
        hook_output['emb'] = output.detach().cpu().numpy()

    handle = model.bn3.register_forward_hook(hook_fn)
    with torch.no_grad():
        for ft, lb, _ in loader:
            ft = ft.to(dev)
            model(ft)
            embeddings.append(hook_output['emb'].copy())
            labels.append(lb.numpy())
    handle.remove()
    return np.concatenate(embeddings, 0), np.concatenate(labels, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--device', type=int, default=2)
    args = parser.parse_args()
    fi = args.fold

    dev = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"Fold {fi} [raw bio embedding] on {dev}")

    src_fold = os.path.join(SRC_BASE, f"fold_{fi}")
    dst_fold = os.path.join(DST_BASE, f"fold_{fi}")
    os.makedirs(dst_fold, exist_ok=True)

    cache_path = os.path.join(dst_fold, "pam_bio_emb_raw.npz")
    if os.path.exists(cache_path):
        print(f"  缓存已存在，跳过: {cache_path}")
        d = np.load(cache_path)
        print(f"    → {d['emb'].shape[0]} samples, dim={d['emb'].shape[1]}, paths={len(d['paths'])}")
        return

    print("  加载模型 ...")
    model, cf, af = mk_model(dev)
    model.load_state_dict(torch.load(os.path.join(src_fold, "eos_model.pth"),
                                     map_location=dev, weights_only=True))

    print(f"  提取 raw bio embedding from {RAW_LIST} ...")
    ld, sorted_paths = mk_loader(RAW_LIST, af, cf)
    emb, labels = extract_embeddings(model, dev, ld)
    # paths 存为固定宽度字符串数组，读取时无需 allow_pickle
    np.savez(cache_path, emb=emb, labels=labels, paths=np.array(sorted_paths))
    print(f"    → {emb.shape[0]} samples, dim={emb.shape[1]} → {cache_path}")


if __name__ == "__main__":
    main()
