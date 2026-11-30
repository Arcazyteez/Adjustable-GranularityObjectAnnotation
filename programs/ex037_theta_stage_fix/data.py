"""
ex037：θ の段階で80種類以外の物体の箱が捨てられる原因の分析と修正に用いるデータ（order_072）．

- 全体の流れの箱：ex030 の採用した組み合わせ（split_abstain）の箱ごとの量（OWLv2@50）
- 視覚言語モデルの答えと量：ex036 で OWLv2@50 の全ての箱について求めたキャッシュ（新たには求めない）
- 正解：ex020 の COCO の細かい正解，ex023 の LVIS の80種類以外の物体の正解
- LVIS の確認済みのカテゴリ：LVIS は画像ごとに一部のカテゴリだけを確かめて注釈する（federated）．画像ごとに，
  注釈があり全てを注釈したカテゴリ（注釈のあるカテゴリから not_exhaustive_category_ids を除いたもの）と，
  無いことを確かめたカテゴリ（neg_category_ids）を「確認済み」とする．
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import json
import os
import sys

import torch
from nltk.corpus import wordnet as wn

EX_NAME = "ex037_theta_stage_fix"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
LVIS_PATH = os.path.join(PROJECT_ROOT, "datasets", "lvis", "lvis_v1_val.json")
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex019": "ex019_coco_owl_alphaclip_wordnet",
                "ex020": "ex020_coco_owl_alphaclip_granularity", "ex021": "ex021_coco_owl_rejection",
                "ex023": "ex023_lvis_noncoco_naming", "ex026": "ex026_open_rejection_hybrid",
                "ex029": "ex029_judge_score_combination", "ex030": "ex030_naming_accuracy",
                "ex034": "ex034_vlm_naming", "ex035": "ex035_sam_vlm_granularity", "ex036": "ex036_noncoco_box_selection"}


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
        list[dict]: 画像ごとの箱の量．
    """
    return load_module("ex036")[0].load_records(split)


def load_vlm(split):
    """
    ex036 で求めた全ての箱の視覚言語モデルの量．

    Args:
        split (str): "dev" または "test"．

    Returns:
        dict[int, dict]: 画像ID → {"answers"（長さK），"conf"（K），"yes"（K）}．
    """
    return torch.load(os.path.join(load_module("ex036")[0].DATASET_DIR, f"vlm_{split}.pt"), weights_only=False)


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


def lvis_verified():
    """
    LVIS の画像ごとの確認済みのカテゴリ（WordNet 3.0 に存在する Synset のみ）．

    Returns:
        dict[int, frozenset[str]]: 画像ID → 確認済みのカテゴリの Synset 名
            （注釈があり not_exhaustive でないカテゴリと，neg_category_ids のカテゴリ）．
    """
    with open(LVIS_PATH) as f:
        lvis = json.load(f)
    cat = {}
    for c in lvis["categories"]:
        try:
            cat[c["id"]] = wn.synset(c["synset"]).name()
        except Exception:  # WordNet 3.0 に存在しない Synset 名
            continue
    pos = {}
    for a in lvis["annotations"]:
        pos.setdefault(a["image_id"], set()).add(a["category_id"])
    out = {}
    for im in lvis["images"]:
        ids = (pos.get(im["id"], set()) - set(im["not_exhaustive_category_ids"])) | set(im["neg_category_ids"])
        out[im["id"]] = frozenset(cat[c] for c in ids if c in cat)
    return out
