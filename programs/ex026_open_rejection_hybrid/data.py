"""
ex026：式6・θ の選び方の変更と，YOLO11x と OWLv2 の箱の組み合わせの評価に用いるデータ（order_060）．

- 画像：ex017 の分割（COCO val2017，seed 42）の dev 500枚，test 500枚
- 検出：ex019 の OWLv2（objectness，OWLv2@50）と YOLO11x（conf 0.25）の検出
- 特徴：ex019 のキャッシュ（OWLv2 と YOLO11x の箱の Alpha-CLIP crop）
- COCO の物体の細かい正解：ex020 の fine_instances，80種類以外の物体：ex023 の noncoco_instances
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import os
import sys

EX_NAME = "ex026_open_rejection_hybrid"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex018": "ex018_owl_region_check",
                "ex019": "ex019_coco_owl_alphaclip_wordnet", "ex020": "ex020_coco_owl_alphaclip_granularity",
                "ex021": "ex021_coco_owl_rejection", "ex023": "ex023_lvis_noncoco_naming"}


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


def load_instances(coco, splits):
    """
    COCO の物体の細かい正解と，80種類以外の物体の正解を読み込む．

    Args:
        coco (dict): ex019 の load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．

    Returns:
        tuple[dict, dict]: 分割 → ex020 の fine_instances の戻り値，分割 → ex023 の noncoco_instances の戻り値．
    """
    e20 = load_module("ex020")
    e23 = load_module("ex023")[0]
    fine = {s: e20[2].fine_instances(coco, ids, e20[0].caption_nouns(coco, ids, s)) for s, ids in splits.items()}
    return fine, {s: e23.noncoco_instances(ids) for s, ids in splits.items()}
