"""
ex024：Alpha-CLIP の入力の混合と大きさによる切り替え（order_058）．

学習は行わない．各入力の語の確率 p（式2）を求めてから，次のいずれかで1つの確率にまとめ，枝ごとに足して名前を付ける（式3，式4）．
- single：1つの入力の確率をそのまま使う
- switch：小さい箱（面積 32² 画素未満）だけ別の入力の確率を使い，それ以外は crop の確率を使う（B）
- mix：p = w p_a + (1 − w) p_b（A．p_a は crop）
80種類の名前（式5）は，COCO の80クラスのうち枝の合計が最大のクラスである．
"""
import numpy as np

from data import SMALL_AREA, load_module

E19_DATA = load_module("ex019")[0]
E20_DATA, E20_MODEL = load_module("ex020")[:2]


def load_namer(embedder):
    """
    VG の木の命名器を作る（語の文の特徴はここで1回だけ求める）．

    Args:
        embedder: ex019 の EmbedderPool.get の戻り値．

    Returns:
        TreeNamer: ex020 の命名器．
    """
    return E20_MODEL.TreeNamer(embedder, E20_DATA.build_tree(), [s for _, s in E19_DATA.coco80_vocab()])


def word_probs(namer, feats, temperature):
    """
    領域ごとの語の確率（式1，式2）．

    Args:
        namer (TreeNamer): 命名器．
        feats (torch.Tensor): 領域の特徴（K×D）．
        temperature (float): 温度 T．

    Returns:
        np.ndarray: 確率（K×W，行の和が1）．
    """
    if len(feats) == 0:
        return np.zeros((0, len(namer.word_nodes)), np.float32)
    return namer.softmax(namer.cosine(feats), temperature).astype(np.float32)


def combine(recipe, probs, areas):
    """
    入力ごとの確率を，条件の作り方（single，switch，mix）で1つにまとめる．

    Args:
        recipe (dict): "kind"（"single"，"switch"，"mix"），"a"（主の入力），"b"（もう1つの入力），"w"（mix の重み）．
        probs (dict[str, np.ndarray]): 入力の名前 → 確率（K×W）．
        areas (np.ndarray): 箱の面積（K）．

    Returns:
        np.ndarray: 確率（K×W）．
    """
    a = probs[recipe["a"]]
    if recipe["kind"] == "single":
        return a
    b = probs[recipe["b"]]
    if recipe["kind"] == "switch":
        return np.where((areas < SMALL_AREA)[:, None], b, a)
    return recipe["w"] * a + (1 - recipe["w"]) * b


def subtree_masses(namer, p):
    """
    全てのノードの枝の確率の合計 m_u（式3）．

    Args:
        namer (TreeNamer): 命名器．
        p (np.ndarray): 語の確率（K×W）．

    Returns:
        np.ndarray: 枝の合計（K×N）．
    """
    return np.asarray((namer.subtree.T @ p.T).T)


def name_from_mass(namer, mass, tau):
    """
    枝の合計が τ 以上のノードのうち最も深いもの（同じ深さなら合計が最大）を出力する（式4．ex020 の subtree_mass と同じ規則）．

    Args:
        namer (TreeNamer): 命名器．
        mass (np.ndarray): 枝の合計（K×N）．
        tau (float): 閾値 τ．

    Returns:
        list[tuple[str | None, str]]: 領域ごとの (出力の Synset 名, 表示の語)．出力なしは (None, "")．
    """
    key = np.where(mass >= tau, namer.depth[None, :] + mass, -np.inf)
    j = key.argmax(axis=1)
    nodes = [namer.nodes[k] if np.isfinite(key[b, k]) else None for b, k in enumerate(j)]
    return load_module("ex020")[2].node_outputs(namer, nodes)


def coarse_class(namer, mass):
    """
    80種類の名前（式5）：COCO の80クラスのうち枝の合計が最大のクラスの Synset 名．

    Args:
        namer (TreeNamer): 命名器．
        mass (np.ndarray): 枝の合計（K×N）．

    Returns:
        list[str]: 領域ごとの Synset 名．
    """
    pos = {n: j for j, n in enumerate(namer.nodes)}
    coco_nodes = [namer.word_nodes[k] for k in namer.coco_idx]
    cols = [pos[n] for n in coco_nodes]
    return [coco_nodes[k] for k in mass[:, cols].argmax(axis=1)] if len(mass) else []
