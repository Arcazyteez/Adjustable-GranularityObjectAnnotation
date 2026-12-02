"""ex044b（order_086）の greedy の式4 のテスト（モデルは読み込まない）．"""
import os
import sys
from types import SimpleNamespace

import numpy as np

EX044B_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex044b_greedy_descent")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX044B_DIR)

import model as E44B_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX044B_DIR)

# 枠 fruit の下に banana（深さ2），枠 material の下に rind < banana_peel（深さ3）
NODES = ["frame:fruit", "frame:material", "banana", "rind", "banana_peel"]
CHILDREN = {"root": ["frame:fruit", "frame:material"], "frame:fruit": ["banana"], "frame:material": ["rind"], "rind": ["banana_peel"]}
NAMER = SimpleNamespace(nodes=NODES, children=CHILDREN)


def test_greedy_follows_largest_branch():
    """確率の大きい枝（果物の banana）で止まり，別の枝の深い banana peel を選ばない．"""
    mass = np.array([[0.9, 0.1, 0.9, 0.1, 0.1]])
    out, m = E44B_MODEL.greedy_name(NAMER, mass, 0.05, "abstain", set())
    assert out == ["banana"] and np.isclose(m[0], 0.9)


def test_greedy_stops_below_tau_and_abstains():
    """子の合計が τ 未満なら止まる．根の子がどれも τ 未満なら答えなし．枠の名前で止まれば abstain で答えなし．"""
    mass = np.array([[0.04, 0.03, 0.04, 0.0, 0.0], [0.9, 0.1, 0.02, 0.1, 0.1]])
    out, _ = E44B_MODEL.greedy_name(NAMER, mass, 0.05, "abstain", {"frame:fruit"})
    assert out == [None, None]
    out, _ = E44B_MODEL.greedy_name(NAMER, mass[1:], 0.05, "none", {"frame:fruit"})
    assert out == ["frame:fruit"]
