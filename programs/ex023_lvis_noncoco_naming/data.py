"""
ex023：COCO の80クラス以外の物体（非COCO物体）の命名の評価に用いるデータ（order_057）．

- 画像：ex017・ex019・ex020・ex021 と同じ COCO val2017 の dev 500枚，test 500枚のうち，LVIS v1 val の注釈がある画像
- 正解：LVIS の注釈のうち，ex018 の定義で「COCO 外の物体」（COCO のクラスの Synset の上位語・下位語・自身でなく，
  レンマ名もクラス名と一致しない）とされたもの．LVIS の各カテゴリには WordNet の Synset が付いており，これを細かい正解とする
- 語彙：ex020 の VG の木（WordNet∩VG の 3,263語 + COCO の80クラス）
他の実験の data，model，train は名前が衝突するため，ex021 と同じ方法で別名として読み込む．
"""
import functools
import importlib
import os
import sys

import numpy as np
from nltk.corpus import wordnet as wn

EX_NAME = "ex023_lvis_noncoco_naming"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex018": "ex018_owl_region_check",
                "ex019": "ex019_coco_owl_alphaclip_wordnet", "ex020": "ex020_coco_owl_alphaclip_granularity",
                "ex021": "ex021_coco_owl_rejection"}


@functools.lru_cache(maxsize=None)
def load_module(experiment):
    """
    他の実験の data，model，train モジュールを読み込む．
    ex023 自身の data，model，train と名前が衝突するため，一時的に sys.modules から外して読み込み，後で戻す．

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


@functools.lru_cache(maxsize=None)
def load_lvis():
    """
    LVIS v1 val の注釈を画像ごとに読み込む（ex018 の load_lvis．WordNet 3.0 に存在する Synset のみ）．

    Returns:
        dict[int, list[dict]]: 画像ID → {"box"（xyxy），"synset"，"name"，"kind"（"coco"/"noncoco"）} のリスト．
    """
    return load_module("ex018")[0].load_lvis()


def noncoco_instances(image_ids):
    """
    画像の非COCO物体の正解を列挙する．

    Args:
        image_ids (list[int]): 画像ID（分割の順）．

    Returns:
        dict[int, list[dict]]: LVIS の注釈がある画像ID → 非COCO物体の {"box"，"synset"，"name"} のリスト（注釈の順）．
                               非COCO物体が無い画像も空のリストとして含める．
    """
    lvis = load_lvis()
    return {i: [g for g in lvis[i] if g["kind"] == "noncoco"] for i in image_ids if i in lvis}


def gt_boxes(instances):
    """
    非COCO物体の正解のボックスを画像ごとの配列にする．

    Args:
        instances (dict[int, list[dict]]): noncoco_instances の戻り値．

    Returns:
        dict[int, np.ndarray]: 画像ID → ボックス（G×4，xyxy，float32）．
    """
    return {i: np.array([g["box"] for g in items], np.float32).reshape(-1, 4) for i, items in instances.items()}


@functools.lru_cache(maxsize=None)
def tree_synsets():
    """
    VG の木の語（枠を除く）の Synset の集合．

    Returns:
        frozenset[str]: Synset 名の集合．
    """
    tree = load_module("ex020")[0].build_tree()
    return frozenset(tree["synset"][n] for n in tree["nodes"] if tree["words"][n] is not None)


@functools.lru_cache(maxsize=None)
def coverage_kind(synset_name):
    """
    非COCO物体の正解の Synset が語彙でどこまで表せるかを判定する．

    Args:
        synset_name (str): 正解の Synset 名．

    Returns:
        str: "exact"（Synset 自身が語彙にある），"descendant"（自身は無いが下位語が語彙にある），
             "ancestor"（評価の集合に入る深さ4以上の上位語だけが語彙にある），"none"（いずれも無い）．
    """
    vocab = tree_synsets()
    e20 = load_module("ex020")[0]
    if synset_name in vocab:
        return "exact"
    if e20.descendants(synset_name) & vocab:
        return "descendant"
    if (e20.eval_set(synset_name) - {synset_name}) & vocab:
        return "ancestor"
    return "none"


def synset_depth(synset_name):
    """
    Synset の WordNet の根からの最短の深さ．

    Args:
        synset_name (str): Synset 名．

    Returns:
        int: 深さ．
    """
    return wn.synset(synset_name).min_depth()
