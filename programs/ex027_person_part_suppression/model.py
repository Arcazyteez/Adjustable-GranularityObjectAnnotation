"""
ex027：人の一部や持ち物の箱で，枠 person の語の確率を下げる処理（order_061）．

箱 b と person の箱 p について，
- 包含率 c = |b ∩ p| / |b|（b のうち p に入っている面積の割合）
- 面積比 a = |b| / |p|
を求め，c ≥ C かつ a ≤ A となる p が1つでもあれば，b を「人の一部か持ち物」とみなす．
その箱では，枠 person の語（person とその下位語）の確率に λ を掛け，和が1になるよう正規化し直す．
その後は今の提案手法と同じく，枝ごとに足して（式3）名前を付ける（式4，式5）．
order_062：箱自体の枠 person の確率の合計 m_person が G 以上なら，人らしい箱とみなして処理しない条件を加えた（person_like_mask）．
"""
import numpy as np


def part_mask(boxes, persons, contain, area_ratio):
    """
    各箱が「人の一部か持ち物」かを判定する．

    Args:
        boxes (np.ndarray): 箱（K×4，xyxy）．
        persons (list[np.ndarray]): 箱ごとの person の箱（P×4）．
        contain (float): 包含率の下限 C．
        area_ratio (float): 面積比の上限 A．

    Returns:
        np.ndarray: 判定（K，bool）．
    """
    out = np.zeros(len(boxes), bool)
    for k, (b, ps) in enumerate(zip(np.asarray(boxes, np.float64).reshape(-1, 4), persons)):
        if len(ps) == 0:
            continue
        ps = np.asarray(ps, np.float64).reshape(-1, 4)
        iw = np.clip(np.minimum(b[2], ps[:, 2]) - np.maximum(b[0], ps[:, 0]), 0, None)
        ih = np.clip(np.minimum(b[3], ps[:, 3]) - np.maximum(b[1], ps[:, 1]), 0, None)
        area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
        area_p = np.maximum((ps[:, 2] - ps[:, 0]) * (ps[:, 3] - ps[:, 1]), 1e-9)
        out[k] = bool(((iw * ih / area_b >= contain) & (area_b / area_p <= area_ratio)).any())
    return out


def suppress_person(p, mask, person_words, lam):
    """
    判定した箱で，枠 person の語の確率に λ を掛けて正規化し直す．

    Args:
        p (np.ndarray): 語の確率（K×W）．
        mask (np.ndarray): part_mask の戻り値（K）．
        person_words (np.ndarray): 枠 person の語か（W，bool）．
        lam (float): 掛ける係数 λ（0 なら person の語を除く）．

    Returns:
        np.ndarray: 確率（K×W，行の和が1）．
    """
    if not mask.any():
        return p
    q = p.copy()
    q[np.ix_(mask, person_words)] *= lam
    q[mask] /= q[mask].sum(axis=1, keepdims=True)
    return q


def person_like_mask(p, person_words, gate):
    """
    箱自体が人らしいか（枠 person の語の確率の合計が G 以上か）を判定する（order_062）．

    Args:
        p (np.ndarray): 語の確率（K×W）．
        person_words (np.ndarray): 枠 person の語か（W，bool）．
        gate (float | None): 閾値 G（None なら全ての箱を人らしくないとする）．

    Returns:
        np.ndarray: 人らしい箱か（K，bool）．
    """
    if gate is None:
        return np.zeros(len(p), bool)
    return p[:, person_words].sum(axis=1) >= gate
