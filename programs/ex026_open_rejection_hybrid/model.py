"""
ex026：箱ごとの量と，式6 の判定のスコア（order_060）．

学習は行わない．Alpha-CLIP crop の特徴から，T = 1 の語の確率（式2）と枝の合計（式3）を求め，次の量を箱ごとに保存する．
- label：80種類の名前（式5．80クラスのうち枝の合計が最大のクラス），coco_mass：その枝の合計
- out_sub：細かい名前（式4．τ 以上で最も深いノード），fine_mass：そのノードの枝の合計（出力なしは0）
- nonother：1 − （枠 other の枝の合計）．辞書のうち other 以外のどこかに属する確率
- coco_name：細かい名前が COCO の80クラスか，その下位語であるか（θ を2つに分けるときの箱の種類）

式6 のスコア（SCORE_TYPES）：
- coco_mass：80種類の枝の合計 × 物らしさ（今の提案手法の mass_joint）
- fine_mass：式4 で選んだ語の枝の合計 × 物らしさ
- nonother：other 以外の合計 × 物らしさ
物らしさは OWLv2 の objectness，YOLO11x の箱では YOLO の確信度である．
"""
import numpy as np

from data import load_module

E20_DATA = load_module("ex020")[0]
E20_TRAIN = load_module("ex020")[2]
E21_MODEL = load_module("ex021")[1]
SCORE_TYPES = ["coco_mass", "fine_mass", "nonother"]
OTHER_FRAME = "frame:other"


def is_coco_name(synset_name, coco_synsets):
    """
    出力の Synset が COCO の80クラスか，その下位語であるかを判定する．

    Args:
        synset_name (str | None): 出力の Synset 名（出力なしは None）．
        coco_synsets (frozenset[str]): COCO の80クラスの Synset 名．

    Returns:
        bool: COCO の80クラスかその下位語なら True（出力なしは False）．
    """
    if synset_name is None:
        return False
    return synset_name in coco_synsets or bool(set(E20_DATA.hypernym_distances(synset_name)) & coco_synsets)


def box_quantities(namer, feats, tau):
    """
    箱ごとの量を求める．

    Args:
        namer (TreeNamer): ex020 の命名器（Alpha-CLIP の語の特徴）．
        feats (torch.Tensor): 箱の特徴（K×D）．
        tau (float): 式4 の τ．

    Returns:
        dict: "label"（K のクラス名），"top"（[[クラス名]] の長さK），"coco_mass"，"fine_mass"，"nonother"（K），
              "out_sub"（(Synset 名, 語) の長さK），"coco_name"（K，bool）．
    """
    k = len(feats)
    if k == 0:
        z = np.zeros(0, np.float32)
        return {"label": [], "top": [], "coco_mass": z, "fine_mass": z, "nonother": z, "out_sub": [], "coco_name": np.zeros(0, bool)}
    tree = namer.tree
    node_pos = {n: j for j, n in enumerate(namer.nodes)}
    coco_nodes = [namer.word_nodes[j] for j in namer.coco_idx]
    names = [tree["words"][n] for n in coco_nodes]
    mass = np.asarray((namer.subtree.T @ namer.softmax(namer.cosine(feats), 1.0).T).T)          # K×N
    cm = mass[:, [node_pos[n] for n in coco_nodes]]
    best = cm.argmax(axis=1)
    key = np.where(mass >= tau, namer.depth[None, :] + mass, -np.inf)
    j = key.argmax(axis=1)
    found = np.isfinite(key[np.arange(k), j])
    sub = [namer.nodes[x] if ok else None for x, ok in zip(j, found)]
    out_sub = E20_TRAIN.node_outputs(namer, sub)
    coco = frozenset(E20_DATA.class_synsets().values())
    return {"label": [names[b] for b in best], "top": [[names[b]] for b in best],
            "coco_mass": cm.max(axis=1).astype(np.float32),
            "fine_mass": np.where(found, mass[np.arange(k), j], 0.0).astype(np.float32),
            "nonother": (1 - mass[:, node_pos[OTHER_FRAME]]).astype(np.float32),
            "out_sub": out_sub, "coco_name": np.array([is_coco_name(s, coco) for s, _ in out_sub], bool)}


def judge_scores(record, score_type):
    """
    1枚の画像の式6 のスコアを求め，重複・部分の除去（nms_contain，80種類の名前ごと）で除く箱を −∞ にする．

    Args:
        record (dict): 画像ごとの箱の量（"boxes"，"det_scores"，"label" と box_quantities の値）．
        score_type (str): SCORE_TYPES のいずれか．

    Returns:
        np.ndarray: スコア（K，float64）．
    """
    s = (record[score_type] * record["det_scores"]).astype(np.float64)
    keep = E21_MODEL.dedup_mask(record["boxes"], record["label"], s, "nms_contain")
    return np.where(keep, s, -np.inf)


def group_mask(record, mode):
    """
    θ を2つに分けるときの箱の組（True の箱に1つ目の θ，False の箱に2つ目の θ を使う）．

    Args:
        record (dict): 画像ごとの箱の量（"coco_name"，"det" を持つ）．
        mode (str): "single"，"split"（細かい名前が COCO のクラスかその下位語か），"det_split"（YOLO11x の箱か OWLv2 の箱か）．

    Returns:
        np.ndarray: 組（K，bool）．"single" では全て True．
    """
    if mode == "det_split":
        return record["det"] == "YOLO11x"
    if mode == "split":
        return np.asarray(record["coco_name"], bool)
    return np.ones(len(record["det"]), bool)


def effective_scores(record, scores, theta_coco, theta_non, mode="split"):
    """
    θ を箱の組で分ける場合のスコア：1つ目の組の箱は s − θ_coco，それ以外は s − θ_non とし，0 以上を残す．

    Args:
        record (dict): 画像ごとの箱の量（"coco_name"，"det" を持つ）．
        scores (np.ndarray): judge_scores の戻り値（K）．
        theta_coco (float): 1つ目の組（COCO の名前の箱，または YOLO11x の箱）の θ．
        theta_non (float): それ以外の箱の θ．
        mode (str): group_mask の mode．

    Returns:
        np.ndarray: スコア（K）．θ = −∞ の箱は +∞（−∞ のスコアは −∞ のまま）．
    """
    th = np.where(group_mask(record, mode), theta_coco, theta_non)
    with np.errstate(invalid="ignore"):
        out = np.where(np.isneginf(th), np.inf, scores - th)
    return np.where(np.isneginf(scores), -np.inf, out)
