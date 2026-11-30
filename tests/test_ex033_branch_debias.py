"""ex033（order_068）の大きい枝への偏りを直す細かい名前の選び方のテスト．"""
import os
import sys

import numpy as np
import scipy.sparse as sp

EX033_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex033_branch_debias")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX033_DIR)

import model as E33_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX033_DIR)


class ToyNamer:
    """大きい枝 big（語 b1〜b4）と小さい枝 small（語 s1）からなる木．ノードは big，b1〜b4，s1．"""
    nodes = ["big.n.01", "b1.n.01", "b2.n.01", "b3.n.01", "b4.n.01", "s1.n.01"]
    depth = np.array([1, 2, 2, 2, 2, 1])
    generic = frozenset()
    rows = [0, 0, 1, 1, 2, 2, 3, 3, 4]
    cols = [1, 0, 2, 0, 3, 0, 4, 0, 5]
    subtree = sp.csr_matrix((np.ones(9, np.float32), (rows, cols)), shape=(5, 6))


P = np.array([[0.04, 0.04, 0.04, 0.04, 0.84]])   # 大きい枝の合計は 0.16，小さい枝の語 s1 が最大（0.84）


def test_topk_nodes():
    """確率が上位1位の語（s1）を含むノードは s1 だけ．"""
    hot = E33_MODEL.topk_nodes(ToyNamer, P, 1)
    assert hot.tolist() == [[False, False, False, False, False, True]]


def test_choose_fine_topk_blocks_big_branch():
    """小さい確率の合計で大きい枝（big）が選ばれる場合に，上位1位の語を含む条件で s1 に変わる．"""
    q = np.array([[0.15, 0.15, 0.15, 0.15, 0.4]])      # 1位の語は s1（0.4），big の合計は 0.6
    pm = np.ones(6) * 0.1
    nodes, _ = E33_MODEL.choose_fine(ToyNamer, q, pm, 0.3, {"lift": None, "topk": None, "conf": None})
    assert nodes == ["big.n.01"]
    nodes, m = E33_MODEL.choose_fine(ToyNamer, q, pm, 0.3, {"lift": None, "topk": 1, "conf": None})
    assert nodes == ["s1.n.01"] and np.isclose(m[0], 0.4)


def test_choose_fine_lift_and_conf():
    """lift：平均より十分大きい枝だけ選べる．conf：確率1位が c 未満なら答えなし．"""
    q = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]])
    pm = np.array([0.79, 0.2, 0.2, 0.2, 0.2, 0.01])
    nodes, _ = E33_MODEL.choose_fine(ToyNamer, q, pm, 0.25, {"lift": 2, "topk": None, "conf": None})
    assert nodes == [None]                              # big は 0.8 / 0.79 ≈ 1 < 2
    nodes, _ = E33_MODEL.choose_fine(ToyNamer, q, pm, 0.05, {"lift": 2, "topk": None, "conf": None})
    assert nodes == ["s1.n.01"]                         # s1 は 0.2 / 0.01 = 20 ≥ 2
    nodes, m = E33_MODEL.choose_fine(ToyNamer, q, pm, 0.05, {"lift": None, "topk": None, "conf": 0.3})
    assert nodes == [None] and m[0] == 0
