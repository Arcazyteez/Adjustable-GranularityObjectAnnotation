"""
ex036：80種類以外の物体の箱の選別の改善に用いるデータ（order_071）．

- 全体の流れの箱：ex030 の採用した組み合わせ（split_abstain）の箱ごとの量のキャッシュ（OWLv2@50）
- 正解：ex020 の COCO の細かい正解，ex023 の LVIS の80種類以外の物体の正解
- 視覚言語モデルの答えと量：本実験で OWLv2@50 の全ての箱について求め，DATASET_DIR にキャッシュする
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import os
import sys

import torch

EX_NAME = "ex036_noncoco_box_selection"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex019": "ex019_coco_owl_alphaclip_wordnet",
                "ex020": "ex020_coco_owl_alphaclip_granularity", "ex021": "ex021_coco_owl_rejection",
                "ex023": "ex023_lvis_noncoco_naming", "ex026": "ex026_open_rejection_hybrid",
                "ex029": "ex029_judge_score_combination", "ex030": "ex030_naming_accuracy",
                "ex034": "ex034_vlm_naming", "ex035": "ex035_sam_vlm_granularity"}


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


def load_records(split):
    """
    採用した組み合わせの箱ごとの量（ex030 の split_abstain，OWLv2@50）．

    Args:
        split (str): "dev" または "test"．

    Returns:
        list[dict]: 画像ごとの箱の量（"boxes"（K×4），"det_scores"，"label"，"coco_mass"，"fine_mass"，"nonother"，"out_sub" など）．
    """
    e30 = load_module("ex030")[0]
    return torch.load(os.path.join(e30.DATASET_DIR, f"records_split_abstain_{split}.pt"), weights_only=False)


def load_instances(coco, splits):
    """
    COCO の物体の細かい正解と，80種類以外の物体の正解を読み込む．

    Args:
        coco (dict): ex019 の load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．

    Returns:
        tuple[dict, dict]: 分割 → ex020 の fine_instances の戻り値，分割 → ex023 の noncoco_instances の戻り値．
    """
    return load_module("ex035")[0].load_instances(coco, splits)
