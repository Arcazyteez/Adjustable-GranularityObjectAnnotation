"""
ex023：非COCO物体の命名に用いるモデルと命名の手順（order_057）．

学習は行わず，ex019 の埋め込みモデル（CLIP，Alpha-CLIP）と ex020 の命名の手順（TreeNamer，full_chain）をそのまま用いる．
命名の手順（ex020 と同じ名前）：
- coarse：COCO の80クラスの softmax が最大の語（YOLO などの閉じた語彙と同じ出力の範囲）
- wn_hyponym：COCO の80クラスから WordNet の直接の下位語を1段ずつたどる（前回の提案手法）
- vg_flat：辞書の全ての語の確率が最大の語（1語を選ぶ）
- vg_subtree：枝ごとに確率を足し，合計が τ 以上で最も深い語（今回の提案手法．式3，式4）
"""
import numpy as np

from data import load_module

E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
PROCEDURES = ["coarse", "wn_hyponym", "vg_flat", "vg_subtree"]


def load_namer(embedder):
    """
    VG の木の命名器を作る（語の文の特徴はここで1回だけ求める）．

    Args:
        embedder: ex019 の EmbedderPool.get の戻り値．

    Returns:
        TreeNamer: ex020 の命名器．
    """
    return E20_MODEL.TreeNamer(embedder, E20_DATA.build_tree(), [s for _, s in E19_DATA.coco80_vocab()])


def wn_chain_rows(embedder, feats):
    """
    前回の提案手法（WordNet の下位語を1段ずつたどる）の出力の列を，θ_f = −∞ で葉まで求める．

    Args:
        embedder: 埋め込みモデル．
        feats (torch.Tensor): 領域の特徴（K×D）．

    Returns:
        list[list[dict]]: 領域ごとの出力の列（ex020 の full_chain の戻り値）．
    """
    vocab = E19_DATA.coco80_vocab()
    return [E20_MODEL.full_chain(embedder, feats[k:k + 1], vocab, "softmax") for k in range(len(feats))]


def name_regions(namer, cos, chains, procedure, params):
    """
    1枚の画像の領域に，命名の手順で名前を付ける．

    Args:
        namer (TreeNamer): 命名器．
        cos (np.ndarray): 領域と語のコサイン類似度（K×W）．
        chains (list[list[dict]] | None): wn_chain_rows の戻り値（wn_hyponym と coarse で用いる）．
        procedure (str): PROCEDURES のいずれか．
        params (dict): 条件（vg_flat は "tau"，vg_subtree は "T" と "tau"，wn_hyponym は "theta_f" と "max_depth"）．

    Returns:
        list[tuple[str | None, str]]: 領域ごとの (出力の Synset 名, 表示の語)．出力なしは (None, "")．
    """
    if len(cos) == 0:
        return []
    if procedure == "coarse":
        return [E20_TRAIN.label_of(c[:1]) for c in chains]
    if procedure == "wn_hyponym":
        return [E20_TRAIN.label_of(E20_MODEL.truncate(c, params["theta_f"], params["max_depth"])) for c in chains]
    if procedure == "vg_flat":
        return E20_TRAIN.node_outputs(namer, namer.flat(cos, params["tau"]))
    return E20_TRAIN.node_outputs(namer, namer.subtree_mass(cos, params["T"], params["tau"]))


def top_words(namer, cos_row, k=3):
    """
    1つの領域で確率が高い語を返す（定性的な例の表示用）．

    Args:
        namer (TreeNamer): 命名器．
        cos_row (np.ndarray): コサイン類似度（長さW）．
        k (int): 返す語の数．

    Returns:
        list[tuple[str, float]]: (語, 確率) のリスト．
    """
    p = namer.softmax(cos_row[None, :])[0]
    idx = np.argsort(-p)[:k]
    return [(namer.tree["words"][namer.word_nodes[j]], float(p[j])) for j in idx]
