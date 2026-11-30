"""
ex027：人の一部や持ち物の箱で person を下げる処理の評価に用いるデータ（order_061）．

データと正解は ex024 と同じ（ex024 の load_sets）：
- COCO の物体：正解の箱と，キャプションから作った細かい正解（ex020）
- 80種類以外の物体：LVIS v1 val の COCO 外の物体（ex023）
person の箱は，同じ画像の COCO の正解の person の箱とする（COCO の物体では自分自身を除く）．
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import os
import sys

import numpy as np

EX_NAME = "ex027_person_part_suppression"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex019": "ex019_coco_owl_alphaclip_wordnet",
                "ex020": "ex020_coco_owl_alphaclip_granularity", "ex023": "ex023_lvis_noncoco_naming",
                "ex024": "ex024_alphaclip_input_mix"}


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


def person_boxes(data_split, s, image_id):
    """
    1枚の画像の各箱に対する，参照する person の箱の集合を返す．

    Args:
        data_split (dict): ex024 の load_sets の戻り値（1つの分割）．
        s (str): "coco" または "noncoco"．
        image_id (int): 画像ID．

    Returns:
        list[np.ndarray]: 箱ごとの person の箱（P×4）．COCO の物体では自分自身を除く．
    """
    gt = data_split["coco"]
    boxes = np.asarray(gt["boxes"][image_id], np.float32).reshape(-1, 4)
    is_person = np.array([c == "person" for c in gt["classes"][image_id]], bool)
    n = len(data_split[s]["boxes"][image_id])
    if s == "noncoco":
        return [boxes[is_person]] * n
    return [boxes[is_person & (np.arange(len(boxes)) != k)] for k in range(n)]
