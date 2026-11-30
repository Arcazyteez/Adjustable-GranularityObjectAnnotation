"""
ex033：大きい枝への偏りを直す細かい名前の選び方（order_068）．学習は行わない．

式4（枝の合計 m_u が τ 以上で最も深いノード）に，次の条件を加える（params の値が None なら加えない）．
- lift：m_u / m̄_u ≥ ℓ のノードだけを選べる（m̄_u は dev の全ての正解の箱での平均の枝の合計）
- topk：枝の中に，確率が上位 k 位以内の語があるノードだけを選べる
- conf：確率1位の語の確率が c 未満の箱は答えなしにする
枠の名前（ex030 の generic_nodes）は答えなしにする（採用した名前の付け方）．80種類の名前（式5）は変えない．
"""
import numpy as np

from data import load_module

E20_DATA, _, E20_TRAIN = load_module("ex020")
E26_MODEL = load_module("ex026")[1]
E30_MODEL = load_module("ex030")[1]
NO_PARAMS = {"lift": None, "topk": None, "conf": None}


def subtree_masses(namer, p):
    """
    全てのノードの枝の合計（式3）．

    Args:
        namer (TreeNamer): ex020 の命名器．
        p (np.ndarray): 語の確率（K×W）．

    Returns:
        np.ndarray: 枝の合計（K×N）．
    """
    return np.asarray((namer.subtree.T @ p.T).T)


def topk_nodes(namer, p, k):
    """
    箱ごとに，確率が上位 k 位以内の語を枝に含むノードを求める．

    Args:
        namer (TreeNamer): ex020 の命名器（subtree：語 × ノードの疎行列）．
        p (np.ndarray): 語の確率（K×W）．
        k (int): 上位の数．

    Returns:
        np.ndarray: 含むかどうか（K×N，bool）．
    """
    top = np.argsort(-p, axis=1)[:, :k]
    hot = np.zeros(p.shape, np.float32)
    np.put_along_axis(hot, top, 1.0, axis=1)
    return np.asarray((namer.subtree.T @ hot.T).T) > 0


def choose_fine(namer, p, prior_mass, tau, params):
    """
    条件を加えた式4 で，細かい名前のノードとその枝の合計を選ぶ（枠の名前は答えなし）．

    Args:
        namer (TreeNamer): ex020 の命名器．
        p (np.ndarray): 細かい名前に使う語の確率（K×W）．
        prior_mass (np.ndarray): 平均の枝の合計 m̄（N）．
        tau (float): τ．
        params (dict): "lift"，"topk"，"conf"（None は条件なし）．

    Returns:
        tuple[list[str | None], np.ndarray]: 出力のノード（答えなしは None），その枝の合計（K）．
    """
    mass = subtree_masses(namer, p)
    ok = mass >= tau
    if params["lift"] is not None:
        ok &= mass >= params["lift"] * np.clip(prior_mass, 1e-12, None)[None, :]
    if params["topk"] is not None:
        ok &= topk_nodes(namer, p, params["topk"])
    key = np.where(ok, namer.depth[None, :] + mass, -np.inf)
    j = key.argmax(axis=1)
    generic = E30_MODEL.generic_nodes(namer)
    nodes, m = [], np.zeros(len(p), np.float32)
    for b, k in enumerate(j):
        node = namer.nodes[k] if np.isfinite(key[b, k]) else None
        if node in generic or (params["conf"] is not None and p[b].max() < params["conf"]):
            node = None
        nodes.append(node)
        m[b] = mass[b, k] if node is not None else 0.0
    return nodes, m


def quantities_debiased(namer, p_coarse, p_fine, prior_mass, tau, params):
    """
    80種類の名前は p_coarse から（ex030 の quantities），細かい名前は条件を加えた式4 で p_fine から求める．

    Args:
        namer (TreeNamer): ex020 の命名器．
        p_coarse (np.ndarray): 80種類の名前に使う確率（K×W）．
        p_fine (np.ndarray): 細かい名前に使う確率（K×W）．
        prior_mass (np.ndarray): 平均の枝の合計 m̄（N）．
        tau (float): τ．
        params (dict): "lift"，"topk"，"conf"．

    Returns:
        dict: ex030 の quantities と同じキー．
    """
    q = E30_MODEL.quantities(namer, p_coarse, tau, "none")
    if len(p_fine) == 0:
        return q
    nodes, m = choose_fine(namer, p_fine, prior_mass, tau, params)
    out_sub = E20_TRAIN.node_outputs(namer, nodes)
    pos = {n: j for j, n in enumerate(namer.nodes)}
    coco = frozenset(E20_DATA.class_synsets().values())
    mf = subtree_masses(namer, p_fine)
    return q | {"fine_mass": m, "out_sub": out_sub, "nonother": (1 - mf[:, pos[E26_MODEL.OTHER_FRAME]]).astype(np.float32),
                "coco_name": np.array([E26_MODEL.is_coco_name(s, coco) for s, _ in out_sub], bool)}
