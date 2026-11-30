"""
ex032：80種類以外の物体の名前の間違いの原因を判定する関数（order_067）．学習は行わない．

原因（CAUSES．正しくない物体を，上から順に最初に当てはまるものに分ける）：
1. no_answer：答えなし（枠 other や，τ を超える語が無い）
2. vocab_missing：正解の語も，その下位語も，評価に使う深さ4以上の上位語も辞書に無い（原理的に正しくできない）
3. lost_in_tree：正解の語が辞書にあり，細かい名前に使う確率で Top-5 に入るのに，枝ごとの合計（式3，式4）で別の語になった
4. person_part：人の箱の中の箱で，出力が枠 person の語（人の持ち物を人と呼んだ）
5. near_miss：出力と正解の共通の上位語が深い（WordNet の深さ NEAR_DEPTH 以上．似た物と取り違えた）
6. unrecognized：それ以外（画像から正解の物と分からなかった）
"""
import functools

import numpy as np
from nltk.corpus import wordnet as wn

CAUSES = ["no_answer", "vocab_missing", "lost_in_tree", "person_part", "near_miss", "unrecognized"]
CORRECT = {"exact", "finer", "coarse_correct"}
TOP_K = 5
NEAR_DEPTH = 6


def gt_rank(p_row, gt_index):
    """
    正解の語の順位（確率の降順で1から数える）．

    Args:
        p_row (np.ndarray): 1つの箱の語の確率（W）．
        gt_index (int | None): 正解の語の位置（辞書に無ければ None）．

    Returns:
        float: 順位（辞書に無ければ NaN）．
    """
    if gt_index is None:
        return float("nan")
    return float((p_row > p_row[gt_index]).sum() + 1)


@functools.lru_cache(maxsize=None)
def common_depth(a, b):
    """
    2つの Synset の共通の上位語のうち，最も深いものの深さ（WordNet の根からの最短の深さ）．

    Args:
        a (str | None): Synset 名．
        b (str): Synset 名．

    Returns:
        int: 深さ（a が None なら -1）．
    """
    if a is None:
        return -1
    common = wn.synset(a).lowest_common_hypernyms(wn.synset(b))
    return max((c.min_depth() for c in common), default=0)


@functools.lru_cache(maxsize=None)
def wup(a, b):
    """
    Wu-Palmer 類似度．

    Args:
        a (str | None): Synset 名．
        b (str): Synset 名．

    Returns:
        float: 類似度（a が None なら 0）．
    """
    if a is None:
        return 0.0
    return float(wn.synset(a).wup_similarity(wn.synset(b)) or 0.0)


def cause_of(row):
    """
    1つの物体の間違いの原因を判定する（正しい物体は "correct"）．

    Args:
        row (dict): "status"，"coverage"，"rank"，"person_frame"，"inside_person"，"common_depth" を持つ．

    Returns:
        str: "correct" または CAUSES のいずれか．
    """
    if row["status"] in CORRECT:
        return "correct"
    if row["status"] == "none":
        return "no_answer"
    if row["coverage"] == "none":
        return "vocab_missing"
    if row["rank"] <= TOP_K:
        return "lost_in_tree"
    if row["person_frame"] and row["inside_person"]:
        return "person_part"
    if row["common_depth"] >= NEAR_DEPTH:
        return "near_miss"
    return "unrecognized"


def touches_border(box, width, height, margin=2.0):
    """
    箱が画像の端に接しているか（物体が画像の外で切れている可能性）．

    Args:
        box (list[float]): xyxy 形式の箱．
        width (int): 画像の幅．
        height (int): 画像の高さ．
        margin (float): 端とみなす距離（画素）．

    Returns:
        bool: 接していれば True．
    """
    x0, y0, x1, y1 = box
    return bool(x0 <= margin or y0 <= margin or x1 >= width - margin or y1 >= height - margin)
