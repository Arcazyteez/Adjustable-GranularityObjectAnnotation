"""ex025（order_059）の混合した確率による箱の量のテスト．"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

EX025_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex025_pipeline_alpha_mix")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX025_DIR)

import model as E25_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX025_DIR)


class ToyNamer:
    """2つのクラス（a，b）と a の子（a1）からなる木の命名器（ex020 の TreeNamer と同じ属性と計算）．"""

    def __init__(self):
        """語の特徴は単位ベクトル，温度は10とする．"""
        self.word_nodes = ["a.n.01", "b.n.01", "a1.n.01"]
        self.nodes = ["frame:x", "a.n.01", "b.n.01", "a1.n.01"]
        self.tree = {"words": {"frame:x": None, "a.n.01": "a", "b.n.01": "b", "a1.n.01": "a1"},
                     "synset": {"frame:x": None, "a.n.01": "a.n.01", "b.n.01": "b.n.01", "a1.n.01": "a1.n.01"}}
        self.coco_idx = np.array([0, 1])
        self.text = torch.eye(3)
        self.scale = 10.0
        rows, cols = [0, 0, 1, 1, 2, 2, 2], [1, 0, 2, 0, 3, 1, 0]          # 語 → 自身と祖先のノード
        self.subtree = sp.csr_matrix((np.ones(7, np.float32), (rows, cols)), shape=(3, 4))
        self.depth = np.array([1, 2, 2, 3])

    def cosine(self, feats):
        """コサイン類似度（K×W）．"""
        return (feats.float() @ self.text.T).numpy()

    def softmax(self, cos, temperature=1.0):
        """ex020 の TreeNamer.softmax と同じ計算．"""
        z = cos * self.scale / temperature
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)


def test_mixed_probs_weights():
    """w = 1 は入力 a だけ，w = 0.5 は2つの平均で，行の和は1．"""
    namer = ToyNamer()
    fa, fb = torch.tensor([[1.0, 0, 0]]), torch.tensor([[0, 1.0, 0]])
    pa = namer.softmax(namer.cosine(fa))
    pb = namer.softmax(namer.cosine(fb))
    assert np.allclose(E25_MODEL.mixed_probs(namer, fa, fb, 1.0, 1.0), pa)
    mixed = E25_MODEL.mixed_probs(namer, fa, fb, 0.5, 1.0)
    assert np.allclose(mixed, (pa + pb) / 2) and np.allclose(mixed.sum(1), 1)


def test_mixed_quantities_labels():
    """a1 の特徴なら，80種類の名前は a（枝の合計が最大），細かい名前は a1．"""
    namer = ToyNamer()
    f = torch.tensor([[0, 0, 1.0]])
    q = E25_MODEL.mixed_quantities(namer, f, f, 0.5, {"T": 1, "tau": 0.05})
    assert q["out_coarse_mass"][0][0] == "a.n.01"
    assert q["out_sub"][0][0] == "a1.n.01"
    assert q["mass"][0] > 0.9
