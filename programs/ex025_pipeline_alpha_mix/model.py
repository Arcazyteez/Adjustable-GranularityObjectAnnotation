"""
ex025：Alpha-CLIP の2つの入力の語の確率を混ぜて，箱ごとの量（ex021 の box_quantities と同じ形式）を求める（order_059）．

語の確率（式2）を入力ごとに求め，p = w p_a + (1 − w) p_b とする．w = 1 なら ex021 の box_quantities（入力 a だけ）と同じ値になる．
- 枝の合計（式3）：T = 1 の p から求める（ex021 と同じ）
- 細かい名前（式4）：命名の温度 T の p から，枝の合計が τ 以上で最も深いノード
- 80種類の名前（式5）：COCO の80クラスの枝の合計が最大のクラス．"top_mass"，"out_coarse_mass"
- COCO の80クラスだけの softmax（"top"，"conf"，"out_coarse"）：80クラスの中で正規化した確率も同じ重みで混ぜる
"""
import numpy as np

from data import load_module

E20_TRAIN = load_module("ex020")[2]


def mixed_probs(namer, feats_a, feats_b, w, temperature, idx=None):
    """
    2つの入力の語の確率を混ぜる．

    Args:
        namer (TreeNamer): ex020 の命名器．
        feats_a (torch.Tensor): 入力 a の特徴（K×D）．
        feats_b (torch.Tensor): 入力 b の特徴（K×D）．
        w (float): 入力 a の重み．
        temperature (float): 温度 T．
        idx (np.ndarray | None): 語の一部（None なら全ての語）．softmax はこの語の中で正規化する．

    Returns:
        np.ndarray: 確率（K×W'）．
    """
    out = 0.0
    for f, weight in ((feats_a, w), (feats_b, 1 - w)):
        if weight == 0:
            continue
        cos = namer.cosine(f)
        out = out + weight * namer.softmax(cos if idx is None else cos[:, idx], temperature)
    return out


def mixed_quantities(namer, feats_a, feats_b, w, subtree_params):
    """
    混ぜた確率から，箱ごとの量を求める（ex021 の box_quantities と同じキー）．

    Args:
        namer (TreeNamer): ex020 の命名器．
        feats_a (torch.Tensor): 入力 a（crop）の特徴（K×D）．
        feats_b (torch.Tensor): 入力 b（context2）の特徴（K×D）．
        w (float): 入力 a の重み．
        subtree_params (dict): 命名の "T" と "tau"．

    Returns:
        dict: "top"，"conf"，"mass"，"out_coarse"，"out_sub"，"top_mass"，"out_coarse_mass"．
    """
    if len(feats_a) == 0:
        return {"top": [], "conf": np.zeros(0, np.float32), "mass": np.zeros(0, np.float32), "out_coarse": [], "out_sub": [],
                "top_mass": [], "out_coarse_mass": []}
    tree = namer.tree
    coco_nodes = [namer.word_nodes[k] for k in namer.coco_idx]
    names = [tree["words"][n] for n in coco_nodes]
    node_pos = {n: j for j, n in enumerate(namer.nodes)}
    p0 = mixed_probs(namer, feats_a, feats_b, w, 1.0, namer.coco_idx)
    order = np.argsort(-p0, axis=1)[:, :5]
    mass_all = np.asarray((namer.subtree.T @ mixed_probs(namer, feats_a, feats_b, w, 1.0).T).T)
    mass = mass_all[:, [node_pos[n] for n in coco_nodes]]
    order_mass = np.argsort(-mass, axis=1)[:, :5]
    p_name = mixed_probs(namer, feats_a, feats_b, w, subtree_params["T"])
    m_name = np.asarray((namer.subtree.T @ p_name.T).T)
    key = np.where(m_name >= subtree_params["tau"], namer.depth[None, :] + m_name, -np.inf)
    j = key.argmax(axis=1)
    sub = [namer.nodes[k] if np.isfinite(key[b, k]) else None for b, k in enumerate(j)]
    return {"top": [[names[k] for k in row] for row in order], "conf": p0.max(axis=1).astype(np.float32),
            "top_mass": [[names[k] for k in row] for row in order_mass],
            "out_coarse_mass": [(coco_nodes[row[0]], names[row[0]]) for row in order_mass],
            "mass": mass.max(axis=1).astype(np.float32), "out_coarse": [(coco_nodes[row[0]], names[row[0]]) for row in order],
            "out_sub": E20_TRAIN.node_outputs(namer, sub)}
