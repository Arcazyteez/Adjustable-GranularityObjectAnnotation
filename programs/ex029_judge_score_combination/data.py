"""
ex029：式6 のスコアの組み合わせと重複の除去の評価に用いるデータ（order_063）．
箱ごとの量は ex028 の low_harm（person を下げる処理，C = 0.9，A = 0.7，λ = 0.3，G = 0.1）のキャッシュを使う．

- 画像：ex017 の分割（COCO val2017，seed 42）の dev 500枚，test 500枚
- 検出：ex019 の OWLv2（objectness，OWLv2@50）の検出
- 特徴：ex019 のキャッシュ（OWLv2 の箱の Alpha-CLIP crop）
- COCO の物体の細かい正解：ex020 の fine_instances，80種類以外の物体：ex023 の noncoco_instances
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import os
import sys

EX_NAME = "ex029_judge_score_combination"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex018": "ex018_owl_region_check",
                "ex019": "ex019_coco_owl_alphaclip_wordnet", "ex020": "ex020_coco_owl_alphaclip_granularity",
                "ex021": "ex021_coco_owl_rejection", "ex023": "ex023_lvis_noncoco_naming",
                "ex026": "ex026_open_rejection_hybrid", "ex027": "ex027_person_part_suppression",
                "ex028": "ex028_person_part_pipeline"}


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


def load_records(split):
    """
    ex028 の low_harm の箱ごとの量（画像ごと）を読み込む．

    Args:
        split (str): "dev" または "test"．

    Returns:
        list[dict]: 画像ごとの箱の量（ex026 の merge_records と同じ形式）．
    """
    import torch
    path = os.path.join(load_module("ex028")[0].DATASET_DIR, f"records_0.9_0.7_0.3_0.1_{split}.pt")
    return torch.load(path, weights_only=False)
