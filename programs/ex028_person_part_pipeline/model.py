"""
ex028：全体の流れで，人の一部や持ち物の箱の person の確率を下げてから，箱ごとの量を求める（order_062）．

1. 処理の前の語の確率（T = 1）から，ex026 と同じ箱ごとの量を求める（quantities_from_probs）．
2. 人の箱：処理の前の80種類の名前が person で，式6 のスコア（80種類の枝の合計 × 物らしさ）が θ_ref 以上の箱（reference_persons）．
3. ex027 の part_mask と person_like_mask で対象の箱を決め，suppress_person で確率を直し，箱ごとの量を求め直す．
"""
import numpy as np

from data import load_module

E20_DATA, _, E20_TRAIN = load_module("ex020")
E26_MODEL = load_module("ex026")[1]
E27_MODEL = load_module("ex027")[1]


def quantities_from_probs(namer, p, tau):
    """
    語の確率から，箱ごとの量を求める（ex026 の box_quantities と同じキーと計算）．

    Args:
        namer (TreeNamer): ex020 の命名器．
        p (np.ndarray): 語の確率（K×W，T = 1）．
        tau (float): 式4 の τ．

    Returns:
        dict: "label"，"top"，"coco_mass"，"fine_mass"，"nonother"，"out_sub"，"coco_name"．
    """
    k = len(p)
    if k == 0:
        z = np.zeros(0, np.float32)
        return {"label": [], "top": [], "coco_mass": z, "fine_mass": z, "nonother": z, "out_sub": [], "coco_name": np.zeros(0, bool)}
    tree = namer.tree
    node_pos = {n: j for j, n in enumerate(namer.nodes)}
    coco_nodes = [namer.word_nodes[j] for j in namer.coco_idx]
    names = [tree["words"][n] for n in coco_nodes]
    mass = np.asarray((namer.subtree.T @ p.T).T)
    cm = mass[:, [node_pos[n] for n in coco_nodes]]
    best = cm.argmax(axis=1)
    key = np.where(mass >= tau, namer.depth[None, :] + mass, -np.inf)
    j = key.argmax(axis=1)
    found = np.isfinite(key[np.arange(k), j])
    out_sub = E20_TRAIN.node_outputs(namer, [namer.nodes[x] if ok else None for x, ok in zip(j, found)])
    coco = frozenset(E20_DATA.class_synsets().values())
    return {"label": [names[b] for b in best], "top": [[names[b]] for b in best], "coco_mass": cm.max(axis=1).astype(np.float32),
            "fine_mass": np.where(found, mass[np.arange(k), j], 0.0).astype(np.float32),
            "nonother": (1 - mass[:, node_pos[E26_MODEL.OTHER_FRAME]]).astype(np.float32),
            "out_sub": out_sub, "coco_name": np.array([E26_MODEL.is_coco_name(s, coco) for s, _ in out_sub], bool)}


def reference_persons(boxes, labels, scores, theta_ref):
    """
    箱ごとに，参照する人の箱（自分自身を除く）を返す．

    Args:
        boxes (np.ndarray): 箱（K×4）．
        labels (list[str]): 処理の前の80種類の名前（長さK）．
        scores (np.ndarray): 処理の前の式6 のスコア（K）．
        theta_ref (float): 人の箱とみなすスコアの下限．

    Returns:
        list[np.ndarray]: 箱ごとの人の箱（P×4）．
    """
    is_ref = np.array([l == "person" for l in labels], bool) & (scores >= theta_ref)
    idx = np.arange(len(boxes))
    return [boxes[is_ref & (idx != k)] for k in range(len(boxes))]


def suppressed_probs(p, boxes, refs, person_words, params):
    """
    人の一部や持ち物の箱の person の確率を下げる（ex027 の処理）．

    Args:
        p (np.ndarray): 語の確率（K×W）．
        boxes (np.ndarray): 箱（K×4）．
        refs (list[np.ndarray]): reference_persons の戻り値．
        person_words (np.ndarray): 枠 person の語か（W，bool）．
        params (tuple): (C, A, λ, G)．

    Returns:
        tuple[np.ndarray, np.ndarray]: 直した確率（K×W），処理の対象の箱（K，bool）．
    """
    mask = E27_MODEL.part_mask(boxes, refs, params[0], params[1]) & ~E27_MODEL.person_like_mask(p, person_words, params[3])
    return E27_MODEL.suppress_person(p, mask, person_words, params[2]), mask
