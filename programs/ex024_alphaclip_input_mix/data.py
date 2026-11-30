"""
ex024：Alpha-CLIP の入力の混合と大きさによる切り替えの評価に用いるデータ（order_058）．

- 画像：ex017 の分割（COCO val2017，seed 42）の dev 500枚，test 500枚
- COCO の物体：正解の箱と，キャプションから作った細かい正解（ex020 の fine_instances）
- 80種類以外の物体：LVIS v1 val の注釈のうち COCO 外の物体（ex023 の noncoco_instances）．正解は LVIS の Synset
- 特徴：COCO の正解の箱は ex019 のキャッシュ，80種類以外の物体の箱は ex023 のキャッシュ（無い入力は ex023 の関数で計算する）
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import os
import sys

import numpy as np

EX_NAME = "ex024_alphaclip_input_mix"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex019": "ex019_coco_owl_alphaclip_wordnet",
                "ex020": "ex020_coco_owl_alphaclip_granularity", "ex023": "ex023_lvis_noncoco_naming"}
SMALL_AREA = 32 ** 2          # COCO の基準の小さい物体（面積が 32² 画素未満）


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


def box_areas(boxes):
    """
    箱の面積を求める．

    Args:
        boxes (np.ndarray): xyxy形式の箱（K×4）．

    Returns:
        np.ndarray: 面積（K）．
    """
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def load_sets(coco, splits, split):
    """
    1つの分割の COCO の物体と80種類以外の物体の正解と箱を読み込む．

    Args:
        coco (dict): ex019 の load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        split (str): "dev" または "test"．

    Returns:
        dict: "coco"（"instances"：ex020 の fine_instances，"boxes"：画像ID → G×4，"classes"：画像ID → クラス名のリスト）と
              "noncoco"（"instances"：ex023 の noncoco_instances，"boxes"：画像ID → G×4）．
    """
    e19, e20, e23 = load_module("ex019")[0], load_module("ex020"), load_module("ex023")[0]
    nouns = e20[0].caption_nouns(coco, splits[split], split)
    gt = {i: e19.gt_instances(coco, i) for i in splits[split]}
    noncoco = e23.noncoco_instances(splits[split])
    return {"coco": {"instances": e20[2].fine_instances(coco, splits[split], nouns),
                     "boxes": {i: np.asarray(g[0], np.float32).reshape(-1, 4) for i, g in gt.items()},
                     "classes": {i: g[1] for i, g in gt.items()}},
            "noncoco": {"instances": noncoco, "boxes": e23.gt_boxes(noncoco)}}
