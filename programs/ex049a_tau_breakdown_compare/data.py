"""
ex049a：前のスライドの τ ごとの内訳と今の手法の比較のデータ（order_093）．

- 箱ごとの量：ex047 の τ ごとのキャッシュ（datasets/ex047_tau_granularity/records_tau{τ}_{分割}.pt）をそのまま読む
- θ：ex047 の τ ごとに dev の open F で選んだ値（outputs/ex047_tau_granularity/summary.csv）
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import json
import importlib
import os
import sys


EX_NAME = "ex049a_tau_breakdown_compare"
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
                "ex037": "ex037_theta_stage_fix", "ex041": "ex041_dedup_box_choice",
                "ex018": "ex018_owl_region_check", "ex043": "ex043_vocab_sense_fix",
                "ex044": "ex044_vocab_auto_sense",
                "ex044a": "ex044a_vocab_simple_rules",
                "ex045": "ex045_coarse_fine_consistency",
                "ex046": "ex046_threshold_reduction", "ex047": "ex047_tau_granularity", "ex048": "ex048_word_match_eval"}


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


def load_file_module(experiment, filename="model.py"):
    """
    他の実験の1つのファイルだけを別名で読み込む（load_module は data・model・train とその依存を全て読み込み，メモリを多く使うため）．

    Args:
        experiment (str): PROGRAM_DIRS のキー．
        filename (str): ファイル名．

    Returns:
        module: 読み込んだモジュール．
    """
    import importlib.util
    path = os.path.join(PROJECT_ROOT, "programs", PROGRAM_DIRS[experiment], filename)
    spec = importlib.util.spec_from_file_location(f"{experiment}_{filename[:-3]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ex047_records(tau, split):
    """
    ex047 の τ ごとの箱の量を読む．

    Args:
        tau (float): τ．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの箱の量．
    """
    import torch
    return torch.load(os.path.join(PROJECT_ROOT, "datasets", PROGRAM_DIRS["ex047"], f"records_tau{tau:g}_{split}.pt"), weights_only=False)


def ex047_thetas():
    """
    ex047 で τ ごとに選んだ θ．

    Returns:
        dict[float, tuple[float, float]]: τ → (θ_coco，θ_non)．
    """
    import pandas as pd
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "outputs", PROGRAM_DIRS["ex047"], "summary.csv"))
    d = df[df.split == "dev"]
    return {float(t): (float(a), float(b)) for t, a, b in zip(d.tau, d.theta_coco, d.theta_non)}

