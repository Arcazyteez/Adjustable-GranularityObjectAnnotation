"""
ex030：名前の正しさを上げる3つの方法（order_064）．学習は行わない．

1. プロンプトを増やす（text_features_ensemble）：語ごとに，テンプレート TEMPLATES と名前（VG の木の語，"templates_synonyms" では
   WordNet の同義語を最大 MAX_SYNONYMS 個加える）の全ての組の文の特徴を平均し，L2 正規化する．
2. 語の偏りの補正（calibrate）：p'_w ∝ p_w / π_w^η．π_w は dev の全ての正解の箱の語の確率の平均．
3. 枠の名前の扱い（name_with_frame_rule）：式4 の出力が枠の名前（generic_nodes）になった場合に，
   descend：子のうち枝の合計が最大のノードに1段下ろす（子が無ければそのまま），abstain：答えなしにする．
   枠の名前は，枠のノード（木の深さ1）と，枠の直下にあり枠を定める Synset と同じ語（device.n.01，container.n.01，clothing.n.01 など）である．
   初版は枠のノードだけを対象にしたが，間違いの多い device などは枠の直下の語であり処理の対象にならなかったため，実行中に加えた．
   COCO の80クラスの語（person.n.01 など）は，枠の直下にあっても枠の名前としない（2回目の実行で person まで答えなしになったため除いた）．
語の確率（式2，T = 1）→ 補正 → person を下げる処理（ex027，G = 0.1）→ 枝の合計（式3）→ 式4（枠の扱いを含む），式5 の順に計算する．
"""
import numpy as np
import torch
from nltk.corpus import wordnet as wn

from data import load_module

E20_DATA, _, E20_TRAIN = load_module("ex020")
E26_MODEL = load_module("ex026")[1]
TEMPLATES = ["a photo of a {}.", "a photo of the {}.", "a close-up photo of a {}.", "a cropped photo of a {}.",
             "a {} in the scene.", "a photo of a small {}.", "a photo of a large {}."]
MAX_SYNONYMS = 2
PROMPTS = ["single", "templates", "templates_synonyms"]
FRAME_RULES = ["none", "descend", "abstain"]


def word_names(tree, node, synonyms):
    """
    1つの語の名前のリスト（VG の木の語と，必要なら WordNet の同義語）．

    Args:
        tree (dict): ex020 の VG の木．
        node (str): 語のノード（Synset 名）．
        synonyms (bool): WordNet の同義語を加えるかどうか．

    Returns:
        list[str]: 名前（先頭は木の語）．
    """
    names = [tree["words"][node]]
    if synonyms:
        for lemma in wn.synset(node).lemma_names():
            name = lemma.replace("_", " ")
            if name.lower() not in {n.lower() for n in names} and len(names) <= MAX_SYNONYMS:
                names.append(name)
    return names


@torch.no_grad()
def text_features_ensemble(embedder, tree, nodes, prompt):
    """
    語ごとの文の特徴（プロンプトの平均）を求める．

    Args:
        embedder: ex019 の AlphaCLIPEmbedder（base に open_clip の model，tokenizer，device を持つ）．
        tree (dict): ex020 の VG の木．
        nodes (list[str]): 語のノード（TreeNamer.word_nodes の順）．
        prompt (str): PROMPTS のいずれか．

    Returns:
        torch.Tensor: L2 正規化した特徴（W×D，CPU）．
    """
    if prompt == "single":
        return embedder.text_features([tree["words"][n] for n in nodes])
    base = embedder.base
    texts, owner = [], []
    for k, n in enumerate(nodes):
        for name in word_names(tree, n, prompt == "templates_synonyms"):
            for t in TEMPLATES:
                texts.append(t.format(name))
                owner.append(k)
    feats = []
    for i in range(0, len(texts), 512):
        tokens = base.tokenizer(texts[i:i + 512]).to(base.device)
        feats.append(torch.nn.functional.normalize(base.model.encode_text(tokens).float(), dim=-1).cpu())
    feats = torch.cat(feats)
    owner = torch.tensor(owner)
    out = torch.zeros(len(nodes), feats.shape[1]).index_add_(0, owner, feats)
    return torch.nn.functional.normalize(out, dim=-1)


def calibrate(p, prior, eta):
    """
    語の偏りの補正：p'_w ∝ p_w / π_w^η．

    Args:
        p (np.ndarray): 語の確率（K×W）．
        prior (np.ndarray): 語の平均確率 π（W）．
        eta (float): 補正の強さ η（0 なら補正しない）．

    Returns:
        np.ndarray: 補正した確率（K×W，行の和が1）．
    """
    if eta == 0 or len(p) == 0:
        return p
    q = p / np.power(np.clip(prior, 1e-12, None), eta)[None, :]
    return q / q.sum(axis=1, keepdims=True)


def generic_nodes(namer):
    """
    枠の名前のノードの集合（枠のノードと，枠の直下にあり枠を定める Synset と同じ語．COCO の80クラスの語は除く）．namer に保存して使い回す．

    Args:
        namer (TreeNamer): ex020 の命名器（tree を持つ）．テストでは "generic" 属性を直接与えてもよい．

    Returns:
        frozenset[str]: ノード名の集合．
    """
    if not hasattr(namer, "generic"):
        tree = namer.tree
        frame_synsets = {f"frame:{k}": set(v) for k, v in E20_DATA.FRAMES.items()}
        coco = set(E20_DATA.class_synsets().values())
        namer.generic = frozenset(n for n in tree["nodes"] if n not in coco and (tree["parent"][n] == "root"
                                  or n in frame_synsets.get(tree["parent"][n], set())))
    return namer.generic


def name_with_frame_rule(namer, mass, tau, rule):
    """
    式4 で細かい名前を選び，枠の名前になった場合は rule で扱う．

    Args:
        namer (TreeNamer): ex020 の命名器（children，depth，nodes を持つ）．
        mass (np.ndarray): 枝の合計（K×N）．
        tau (float): τ．
        rule (str): FRAME_RULES のいずれか．

    Returns:
        tuple[list[str | None], np.ndarray]: 出力のノード（長さK．答えなしは None），その枝の合計（K）．
    """
    pos = {n: j for j, n in enumerate(namer.nodes)}
    key = np.where(mass >= tau, namer.depth[None, :] + mass, -np.inf)
    j = key.argmax(axis=1)
    out, m = [], np.zeros(len(mass), np.float32)
    for b, k in enumerate(j):
        if not np.isfinite(key[b, k]):
            out.append(None)
            continue
        node = namer.nodes[k]
        generic = node in generic_nodes(namer)
        if generic and rule == "abstain":
            out.append(None)
            continue
        if generic and rule == "descend":
            kids = [c for c in namer.children.get(node, []) if c in pos]
            if kids:
                node = max(kids, key=lambda c: mass[b, pos[c]])
        out.append(node)
        m[b] = mass[b, pos[node]]
    return out, m


def quantities(namer, p, tau, rule):
    """
    確率から箱ごとの量を求める（ex026 の box_quantities と同じキー．細かい名前は枠の扱いを含む）．

    Args:
        namer (TreeNamer): ex020 の命名器．
        p (np.ndarray): 語の確率（K×W）．
        tau (float): τ．
        rule (str): 枠の名前の扱い．

    Returns:
        dict: "label"，"top"，"coco_mass"，"fine_mass"，"nonother"，"out_sub"，"coco_name"，"mass"（K×N）．
    """
    k = len(p)
    if k == 0:
        z = np.zeros(0, np.float32)
        return {"label": [], "top": [], "coco_mass": z, "fine_mass": z, "nonother": z, "out_sub": [], "coco_name": np.zeros(0, bool),
                "mass": np.zeros((0, len(namer.nodes)))}
    pos = {n: j for j, n in enumerate(namer.nodes)}
    coco_nodes = [namer.word_nodes[j] for j in namer.coco_idx]
    names = [namer.tree["words"][n] for n in coco_nodes]
    mass = np.asarray((namer.subtree.T @ p.T).T)
    cm = mass[:, [pos[n] for n in coco_nodes]]
    best = cm.argmax(axis=1)
    nodes, fine_mass = name_with_frame_rule(namer, mass, tau, rule)
    out_sub = E20_TRAIN.node_outputs(namer, nodes)
    coco = frozenset(E20_DATA.class_synsets().values())
    return {"label": [names[b] for b in best], "top": [[names[b]] for b in best], "coco_mass": cm.max(axis=1).astype(np.float32),
            "fine_mass": fine_mass, "nonother": (1 - mass[:, pos[E26_MODEL.OTHER_FRAME]]).astype(np.float32),
            "out_sub": out_sub, "coco_name": np.array([E26_MODEL.is_coco_name(s, coco) for s, _ in out_sub], bool), "mass": mass}


def quantities_split(namer, p_coarse, p_fine, tau, rule):
    """
    プロンプトの使い分け（order_065）：80種類の名前（式5）と80種類の枝の合計は p_coarse から，細かい名前（式4），その枝の合計，
    other 以外の合計は p_fine から求める．2つの確率は同じ木の語の順（TreeNamer.word_nodes）である．

    Args:
        namer (TreeNamer): ex020 の命名器（木の構造だけを使う）．
        p_coarse (np.ndarray): 80種類の名前に使う語の確率（K×W）．
        p_fine (np.ndarray): 細かい名前に使う語の確率（K×W）．
        tau (float): τ．
        rule (str): 枠の名前の扱い．

    Returns:
        dict: quantities と同じキー（"mass" は p_coarse の枝の合計）．
    """
    coarse = quantities(namer, p_coarse, tau, "none")
    fine = quantities(namer, p_fine, tau, rule)
    return coarse | {k: fine[k] for k in ("fine_mass", "nonother", "out_sub", "coco_name")}
