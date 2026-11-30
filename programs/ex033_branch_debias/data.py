"""
ex033：大きい枝への偏りを直す方法の評価に用いるデータ（order_068）．

- 正解の箱：ex024 の load_sets（COCO の物体と80種類以外の物体），person の箱は ex027 の person_boxes
- 全体の流れ：ex019 の OWLv2@50 の検出と ViT-B/16 crop の特徴，ex020・ex023 の正解（load_instances）
- 語の確率と文の特徴：ex030 のキャッシュ
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import os
import sys

EX_NAME = "ex033_branch_debias"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex018": "ex018_owl_region_check",
                "ex019": "ex019_coco_owl_alphaclip_wordnet", "ex020": "ex020_coco_owl_alphaclip_granularity",
                "ex021": "ex021_coco_owl_rejection", "ex023": "ex023_lvis_noncoco_naming",
                "ex026": "ex026_open_rejection_hybrid", "ex027": "ex027_person_part_suppression",
                "ex028": "ex028_person_part_pipeline", "ex029": "ex029_judge_score_combination",
                "ex024": "ex024_alphaclip_input_mix", "ex030": "ex030_naming_accuracy"}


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


