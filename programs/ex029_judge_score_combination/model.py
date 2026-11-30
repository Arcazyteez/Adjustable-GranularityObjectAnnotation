"""
ex029：式6 のスコアの組み合わせと，重複の除去（order_063）．

スコア：r_k = o_k^α (m^coco_k)^β (m^fine_k)^γ (m^nonother_k)^δ
- o_k：物らしさ（OWLv2 の objectness），m^coco：80種類の枝の合計（今の式6），m^fine：式4 で選んだ語の枝の合計，
  m^nonother：枠 other 以外の合計
- 今の式6 は α = β = 1，γ = δ = 0
重複の除去（スコアの降順に，同じグループで先に残した箱と IoU 0.5 以上，または箱の大部分が含まれる箱を除く．ex021 の nms_contain）：
- coco_label：グループは80種類の名前（今の方法）
- noncoco_agnostic：細かい名前が COCO のクラスかその下位語の箱は80種類の名前，それ以外の箱は全て1つのグループ
"""
import itertools

import numpy as np

from data import load_module

E21_MODEL = load_module("ex021")[1]
EXPONENTS = [(a, b, g, d) for a, b, g, d in itertools.product([0.5, 1, 2], [0, 1], [0, 1], [0, 1]) if b + g + d >= 1]
DEDUPS = ["coco_label", "noncoco_agnostic"]
NONCOCO_GROUP = "__noncoco__"


def score_name(exponents):
    """
    指数の組をスコアの名前にする．

    Args:
        exponents (tuple[float]): (α, β, γ, δ)．

    Returns:
        str: 例 "o1_coco1_fine0_non0"．
    """
    a, b, g, d = exponents
    return f"o{a:g}_coco{b}_fine{g}_non{d}"


def combined_score(record, exponents):
    """
    組み合わせたスコア（K）を求める．

    Args:
        record (dict): 画像ごとの箱の量（"det_scores"，"coco_mass"，"fine_mass"，"nonother"）．
        exponents (tuple[float]): (α, β, γ, δ)．

    Returns:
        np.ndarray: スコア（K，float64）．
    """
    a, b, g, d = exponents
    s = np.power(np.clip(record["det_scores"], 0, None).astype(np.float64), a)
    for key, e in (("coco_mass", b), ("fine_mass", g), ("nonother", d)):
        if e:
            s = s * np.power(np.clip(record[key], 0, None).astype(np.float64), e)
    return s


def dedup_groups(record, dedup):
    """
    重複を除くときのグループ（K）．

    Args:
        record (dict): 画像ごとの箱の量（"label"，"coco_name"）．
        dedup (str): DEDUPS のいずれか．

    Returns:
        list[str]: グループの名前（長さK）．
    """
    if dedup == "coco_label":
        return list(record["label"])
    return [l if c else NONCOCO_GROUP for l, c in zip(record["label"], record["coco_name"])]


def judge_scores(record, exponents, dedup):
    """
    1枚の画像の式6 のスコアを求め，重複の除去で除く箱を −∞ にする．

    Args:
        record (dict): 画像ごとの箱の量．
        exponents (tuple[float]): (α, β, γ, δ)．
        dedup (str): DEDUPS のいずれか．

    Returns:
        np.ndarray: スコア（K）．
    """
    s = combined_score(record, exponents)
    keep = E21_MODEL.dedup_mask(record["boxes"], dedup_groups(record, dedup), s, "nms_contain")
    return np.where(keep, s, -np.inf)
