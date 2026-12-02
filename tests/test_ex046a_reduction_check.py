"""ex046a（order_089）の許容幅ごとの削減と採用の規則のテスト（モデルは読み込まない）．"""
import os
import sys

EX046A_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex046a_reduction_check")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX046A_DIR)

import model as E46A_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX046A_DIR)


def test_removed_within():
    """選んだ部品の低下が許容幅を超えた段で止まる．"""
    path = [("P", 0.001), ("Theta", 0.0044)]
    assert E46A_MODEL.removed_within(path, 0.005) == ["P", "Theta"]
    assert E46A_MODEL.removed_within(path, 0.003) == ["P"]


def test_adopted_removals():
    """両方の向きで外せた部品だけを外す．"""
    paths = {"dev_select": [("P", 0.001), ("Theta", 0.0044)], "test_select": [("Theta", 0.002), ("P", 0.0025)]}
    assert E46A_MODEL.adopted_removals(paths, 0.003) == ["P"]
    assert E46A_MODEL.adopted_removals(paths, 0.005) == ["P", "Theta"]
