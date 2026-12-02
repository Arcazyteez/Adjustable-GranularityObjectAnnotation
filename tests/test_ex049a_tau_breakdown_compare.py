"""ex049a（order_093）の内訳の数え方のテスト．"""
import os
import sys

EX_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex049a_tau_breakdown_compare")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX_DIR)

import model as E49A_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX_DIR)


def test_breakdown():
    """exact と finer は「細かくて正しい」にまとめ，割合の合計は1．"""
    b = E49A_MODEL.breakdown(["exact", "finer", "coarse_correct", "wrong", "none", "wrong", "coarse_correct", "exact"])
    assert b == {"fine_correct": 0.375, "coarse_correct": 0.25, "wrong": 0.25, "none": 0.125}
    assert set(E49A_MODEL.OLD_COLUMNS) == set(E49A_MODEL.PARTS)
