"""
ex039：Alpha-CLIP の名前付けの精度が上がらない原因の分析（order_075）．学習は行わない．

- 画像のモデル（MODELS）：Alpha-CLIP（キャッシュ），CLIP，SigLIP（open_clip の学習済みのまま）．CLIP と SigLIP は箱の切り抜き画像を入れる．
- 語の文（prompt_text）：single（"a photo of a {語}"，今の文），hypernym（上位語を加える），gloss（WordNet の定義文を加える）．
- 確率と名前：語の確率は p_w ∝ exp(s·cos_w / T)（s は各モデルの温度）．名前は今の名前の付け方（ex030 の quantities，式3，式4，τ）で出す．
- 語彙の絞り込み（cooc_prior，reweight）：画像の COCO の物体のクラス c について，VG で c と一緒に写る割合 q(w) = max_c C[c, w] / N[c] を求め，
  確率を p'_w ∝ p_w · (q(w) + ε)^λ と補正する．
"""
import copy

import numpy as np
import torch
from nltk.corpus import wordnet as wn

from data import load_module

E17_MODEL = load_module("ex017")[1]
E30_MODEL = load_module("ex030")[1]
TAU = 0.05
EPS = 1e-4
# 名前 → (open_clip のアーキテクチャ，学習済みの重み)．None はキャッシュの特徴を使う Alpha-CLIP
MODELS = {"AlphaCLIP-ViT-B16_crop": None, "AlphaCLIP-ViT-L14_crop": None, "CLIP-ViT-B16": ("ViT-B-16-quickgelu", "openai"),
          "SigLIP-ViT-B16": ("ViT-B-16-SigLIP", "webli"), "SigLIP-SO400M-384": ("ViT-SO400M-14-SigLIP-384", "webli")}


def load_embedder(name):
    """
    CLIP または SigLIP の埋め込みモデル（ex017 の OpenCLIPEmbedder）．

    Args:
        name (str): MODELS のキー（Alpha-CLIP 以外）．

    Returns:
        OpenCLIPEmbedder: 埋め込みモデル．
    """
    arch, pretrained = MODELS[name]
    return E17_MODEL.OpenCLIPEmbedder(name, arch, pretrained)


def model_scale(embedder):
    """
    モデルの学習済みの温度 s（logit_scale の exp）．

    Args:
        embedder: OpenCLIPEmbedder．

    Returns:
        float: 温度．
    """
    return float(embedder.model.logit_scale.detach().exp().cpu())


def prompt_text(word, synset_name, kind):
    """
    語の文．

    Args:
        word (str): 木の語．
        synset_name (str | None): 語の Synset 名．
        kind (str): "single"，"hypernym"，"gloss"．

    Returns:
        str: 文．
    """
    w = word.replace("_", " ")
    if kind == "single" or synset_name is None:
        return f"a photo of a {w}"
    s = wn.synset(synset_name)
    if kind == "hypernym":
        hyper = s.hypernyms() or s.instance_hypernyms()
        return f"a photo of a {w}, a kind of {hyper[0].lemma_names()[0].replace('_', ' ')}" if hyper else f"a photo of a {w}"
    return f"a photo of a {w}, {s.definition()}"


@torch.no_grad()
def encode_texts(embedder, texts, batch_size=256):
    """
    文の特徴（L2正規化．open_clip の tokenizer は長い文を切り詰める）．

    Args:
        embedder: OpenCLIPEmbedder（Alpha-CLIP では .base）．
        texts (list[str]): 文（長さW）．
        batch_size (int): バッチの大きさ．

    Returns:
        torch.Tensor: 特徴（W×D，CPU）．
    """
    feats = []
    for i in range(0, len(texts), batch_size):
        tokens = embedder.tokenizer(texts[i:i + batch_size]).to(embedder.device)
        feats.append(embedder.model.encode_text(tokens).float())
    f = torch.cat(feats)
    return (f / f.norm(dim=-1, keepdim=True)).cpu()


def namer_with(base, text, scale):
    """
    木の構造は base のまま，語の文の特徴と温度だけを変えた命名器．

    Args:
        base (TreeNamer): ex020 の命名器．
        text (torch.Tensor): 語の文の特徴（W×D）．
        scale (float): 温度 s．

    Returns:
        TreeNamer: 命名器．
    """
    n = copy.copy(base)
    n.text, n.scale = text, scale
    return n


def word_probs(namer, feats, temperature):
    """
    語の確率．

    Args:
        namer (TreeNamer): 命名器．
        feats (torch.Tensor): 箱の特徴（G×D）．
        temperature (float): 温度 T．

    Returns:
        np.ndarray: 確率（G×W）．
    """
    if len(feats) == 0:
        return np.zeros((0, len(namer.word_nodes)), np.float32)
    return namer.softmax(namer.cosine(feats), temperature)


def names(namer, p):
    """
    今の名前の付け方（式3，式4，τ = TAU，枠の名前はそのまま）で出した細かい名前．

    Args:
        namer (TreeNamer): 命名器．
        p (np.ndarray): 確率（G×W）．

    Returns:
        list[str | None]: 名前の Synset（長さG）．
    """
    return [s for s, _ in E30_MODEL.quantities(namer, p, TAU, "none")["out_sub"]]


def ranks(p, gt_index):
    """
    正解の語の順位（確率の降順で1から数える）．

    Args:
        p (np.ndarray): 確率（G×W）．
        gt_index (list[int | None]): 正解の語の位置（辞書に無ければ None）．

    Returns:
        np.ndarray: 順位（G，辞書に無ければ NaN）．
    """
    return np.array([float((row > row[g]).sum() + 1) if g is not None else np.nan for row, g in zip(p, gt_index)])


def cooc_prior(C, N, classes):
    """
    画像の COCO の物体のクラスと VG で一緒に写る割合 q(w) = max_c C[c, w] / N[c]．

    Args:
        C (np.ndarray): 共起の回数（80×W）．
        N (np.ndarray): クラスが写る画像の数（80）．
        classes (list[int]): 画像の COCO の物体のクラスの番号．

    Returns:
        np.ndarray | None: q（W）．クラスが無ければ None．
    """
    if not classes:
        return None
    c = sorted(set(classes))
    return (C[c] / np.maximum(N[c], 1)[:, None]).max(axis=0)


def reweight(p, q, lam):
    """
    共起による確率の補正 p'_w ∝ p_w · (q(w) + EPS)^λ．

    Args:
        p (np.ndarray): 確率（G×W）．
        q (np.ndarray | None): cooc_prior の戻り値．
        lam (float): λ．

    Returns:
        np.ndarray: 補正した確率（G×W）．
    """
    if q is None or lam == 0 or len(p) == 0:
        return p
    x = p * np.power(q + EPS, lam)[None]
    return x / x.sum(axis=1, keepdims=True)


def ensemble(p_a, p_b, w):
    """
    2つのモデルの確率の幾何平均 p ∝ p_a^(1−w) · p_b^w．

    Args:
        p_a (np.ndarray): 確率（G×W）．
        p_b (np.ndarray): 確率（G×W）．
        w (float): p_b の重み．

    Returns:
        np.ndarray: 確率（G×W）．
    """
    if len(p_a) == 0:
        return p_a
    z = (1 - w) * np.log(p_a + 1e-12) + w * np.log(p_b + 1e-12)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
