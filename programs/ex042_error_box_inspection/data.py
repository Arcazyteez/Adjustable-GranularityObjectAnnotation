"""
ex042：自動の評価で誤りとされた箱を目で確かめるデータ（order_082）．

- 箱ごとの量と θ：今の提案（ex040a の alpha+cooc_non_l0.25）．ex040b の load_records と ex040d の adopted_theta
- 誤りの種類：ex041 の image_errors（COCO の名前の箱），ex037 の compatible（80種類以外の名前が正解と合うか）
- 写真：ex019 の load_image．正解：箱ごとの量の gt_boxes，gt_labels と ex040 の load_instances（LVIS）
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import os
import sys


EX_NAME = "ex042_error_box_inspection"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex019": "ex019_coco_owl_alphaclip_wordnet",
                "ex020": "ex020_coco_owl_alphaclip_granularity", "ex021": "ex021_coco_owl_rejection",
                "ex023": "ex023_lvis_noncoco_naming", "ex026": "ex026_open_rejection_hybrid",
                "ex027": "ex027_person_part_suppression", "ex028": "ex028_person_part_pipeline",
                "ex029": "ex029_judge_score_combination", "ex030": "ex030_naming_accuracy",
                "ex035": "ex035_sam_vlm_granularity", "ex039": "ex039_alphaclip_naming_causes", "ex040": "ex040_siglip_cooc_pipeline",
                "ex040a": "ex040a_alphaclip_cooc_noncoco",
                "ex040b": "ex040b_alphaclip_cooc_theta_keep",
                "ex040d": "ex040d_adopted_coco80_eval",
                "ex037": "ex037_theta_stage_fix", "ex041": "ex041_dedup_box_choice"}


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
        tuple[dict, dict]: 分割 → fine_instances の戻り値，分割 → noncoco_instances の戻り値．
    """
    return load_module("ex035")[0].load_instances(coco, splits)

