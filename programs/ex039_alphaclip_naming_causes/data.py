"""
ex039：Alpha-CLIP の名前付けの精度が上がらない原因の分析に用いるデータ（order_075）．

- 正解の箱：ex024 の load_sets（80種類以外の物体の正解の箱，dev 2,914個，test 2,687個）と，画像ごとの COCO の物体のクラス
- 正解の箱の特徴：Alpha-CLIP ViT-B/16（crop，context1.5，context2，full）は ex023，Alpha-CLIP ViT-L/14 は ex031 のキャッシュ．
  CLIP と SigLIP は本実験で求め，DATASET_DIR にキャッシュする．
- Visual Genome（VG）の共起：VG の各画像に写る COCO の80クラスと木の語の組の回数（COCO val と重なる画像は除く）
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import collections
import functools
import importlib
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

EX_NAME = "ex039_alphaclip_naming_causes"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex019": "ex019_coco_owl_alphaclip_wordnet",
                "ex020": "ex020_coco_owl_alphaclip_granularity", "ex023": "ex023_lvis_noncoco_naming",
                "ex024": "ex024_alphaclip_input_mix", "ex030": "ex030_naming_accuracy", "ex031": "ex031_alphaclip_large"}


@functools.lru_cache(maxsize=None)
def load_module(experiment):
    """
    他の実験の data，model，train モジュールを読み込む（一時的に sys.modules から外して読み込み，後で戻す）．

    Args:
        experiment (str): PROGRAM_DIRS のキー．

    Returns:
        tuple[module, module, module]: data，model，train．
    """
    names = ("data", "model", "train")
    path = os.path.join(PROJECT_ROOT, "programs", PROGRAM_DIRS[experiment])
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, path)
    try:
        modules = tuple(importlib.import_module(n) for n in names)
    finally:
        sys.path.remove(path)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    return modules


def load_sets(coco, splits, split):
    """
    1つの分割の正解の箱（ex024 の load_sets）．

    Args:
        coco (dict): ex019 の load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        split (str): "dev" または "test"．

    Returns:
        dict: "coco"（"classes"：画像ID → COCO の物体のクラス名のリスト など），"noncoco"（"instances"，"boxes"）．
    """
    return load_module("ex024")[0].load_sets(coco, splits, split)


def cached_noncoco_features(model_name, split):
    """
    他の実験でキャッシュした80種類以外の物体の正解の箱の特徴．

    Args:
        model_name (str): "AlphaCLIP-ViT-B16_{入力}" または "AlphaCLIP-ViT-L14_crop"．
        split (str): 分割．

    Returns:
        dict[int, torch.Tensor]: 画像ID → L2正規化した特徴（G×D）．
    """
    exp = "ex031" if "L14" in model_name else "ex023"
    d = load_module(exp)[0].DATASET_DIR
    f = torch.load(os.path.join(d, f"feat_noncoco_{split}_{model_name}.pt"), weights_only=False)
    return f["feats"] if "feats" in f else f  # ex031 のキャッシュは {"feats"：画像ID → 特徴，"time"：時間}


def vg_cooccurrence(word_synsets, coco_synsets):
    """
    VG の画像ごとの共起の回数（DATASET_DIR にキャッシュする）．COCO のクラス c は，その Synset か下位語の物体があれば写るとする．

    Args:
        word_synsets (list[str | None]): 木の語の Synset（長さW，TreeNamer.word_nodes の順）．
        coco_synsets (list[str]): COCO の80クラスの Synset（長さ80）．

    Returns:
        tuple[np.ndarray, np.ndarray]: 回数 C（80×W：クラス c と語 w が同じ画像に写る画像の数），N（80：クラス c が写る画像の数）．
    """
    path = os.path.join(DATASET_DIR, "vg_cooc.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["C"], z["N"]
    e20 = load_module("ex020")[0]
    coco_val = {im["id"] for im in json.load(open(e20.COCO_VAL_ANNOTATIONS))["images"]}
    excluded = {im["image_id"] for im in json.load(open(os.path.join(e20.VG_DIR, "image_data.json"))) if im.get("coco_id") in coco_val}
    word_index = collections.defaultdict(list)
    for k, s in enumerate(word_synsets):
        if s:
            word_index[s].append(k)
    coco_index = {s: c for c, s in enumerate(coco_synsets)}

    @functools.lru_cache(maxsize=None)
    def classes_of(s):
        """VG の Synset が属する COCO のクラスの番号（自身か上位語が COCO のクラス）．"""
        try:
            return tuple(sorted({coco_index[a] for a in e20.hypernym_distances(s) if a in coco_index}))
        except Exception:
            return ()

    C, N = np.zeros((len(coco_synsets), len(word_synsets)), np.float32), np.zeros(len(coco_synsets), np.float32)
    for im in tqdm(json.load(open(os.path.join(e20.VG_DIR, "objects.json"))), desc="VG の共起", leave=False):
        if im["image_id"] in excluded:
            continue
        syns = {s for o in im["objects"] for s in o.get("synsets", [])}
        cs = sorted({c for s in syns for c in classes_of(s)})
        ws = sorted({k for s in syns for k in word_index.get(s, [])})
        if not cs:
            continue
        N[cs] += 1
        if ws:
            C[np.ix_(cs, ws)] += 1
    os.makedirs(DATASET_DIR, exist_ok=True)
    np.savez(path, C=C, N=N)
    return C, N
