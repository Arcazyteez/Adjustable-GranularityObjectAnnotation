"""
ex038：視覚言語モデルを使わない箱の選別（式6）の改善（order_073）．学習は行わない．

今の提案（ex030 の採用した組み合わせ）は，OWLv2@50 の箱に Alpha-CLIP で80種類の名前（式5）と細かい名前を付け，
式6（物らしさ o²·m_coco·m_fine·m_nonother，COCO のラベルごとの重複の除去，箱の組ごとの θ）で箱を選ぶ．
ex036・ex037 で分かった原因のうち，視覚言語モデルの量を使わずに直せる2つを変える．

- dedup_groups：重複の除去のグループ．coco_label（今の方法）と alpha_fine（細かい名前が COCO のクラスでない箱は，
  Alpha-CLIP の細かい名前でグループを作る．ex036 で枕の箱がベッドの箱に除かれる問題を直した方法）．
- group_score：箱の組ごとの物らしさ．COCO の名前の箱は今の式6 のまま，80種類以外の名前の箱は o^a·m_coco^b·m_fine^g·m_nonother^d．
"""
import numpy as np

from data import load_module

E29_MODEL = load_module("ex029")[1]
E21_MODEL = load_module("ex021")[1]
COCO_EXPONENTS = (2, 1, 1, 1)  # 今の式6：o²·m_coco·m_fine·m_nonother
NONCOCO_PREFIX = "non:"


def dedup_groups(record, dedup):
    """
    重複の除去のグループ．

    Args:
        record (dict): 箱ごとの量（"label"，"coco_name"，"out_sub"）．
        dedup (str): "coco_label" または "alpha_fine"．

    Returns:
        list[str]: グループの名前（長さK）．
    """
    labels = list(record["label"])
    if dedup == "coco_label":
        return labels
    return [l if c else f"{NONCOCO_PREFIX}{s[0]}" for l, c, s in zip(labels, record["coco_name"], record["out_sub"])]


def group_score(record, non_exponents):
    """
    箱の組ごとの物らしさ（COCO の名前の箱は COCO_EXPONENTS，80種類以外の名前の箱は non_exponents）．

    Args:
        record (dict): 箱ごとの量（"det_scores"，"coco_mass"，"fine_mass"，"nonother"，"coco_name"）．
        non_exponents (tuple[float]): 80種類以外の名前の箱の (a, b, g, d)．

    Returns:
        np.ndarray: スコア（K，float64）．
    """
    return np.where(np.asarray(record["coco_name"], bool), E29_MODEL.combined_score(record, COCO_EXPONENTS),
                    E29_MODEL.combined_score(record, tuple(non_exponents)))


def dedup_scores(record, score, dedup):
    """
    重複の除去で除く箱を −∞ にしたスコア（ex021 の nms_contain）．

    Args:
        record (dict): 箱ごとの量．
        score (np.ndarray): group_score の戻り値（K）．
        dedup (str): dedup_groups の dedup．

    Returns:
        np.ndarray: スコア（K）．
    """
    keep = E21_MODEL.dedup_mask(record["boxes"], dedup_groups(record, dedup), score, "nms_contain")
    return np.where(keep, score, -np.inf)
