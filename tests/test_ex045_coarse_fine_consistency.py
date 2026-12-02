"""ex045（order_087）の80種類の名前と細かい名前の整合のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX045_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex045_coarse_fine_consistency")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX045_DIR)

import model as E45_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX045_DIR)

PARENT = {"frame:fruit": "root", "frame:material": "root", "banana": "frame:fruit", "plantain": "banana", "rind": "frame:material",
          "banana_peel": "rind"}
CHILDREN = {"root": ["frame:fruit", "frame:material"], "frame:fruit": ["banana"], "banana": ["plantain"], "frame:material": ["rind"],
            "rind": ["banana_peel"]}
NODES = ["frame:fruit", "frame:material", "banana", "plantain", "rind", "banana_peel"]
POS = {n: j for j, n in enumerate(NODES)}


def test_in_branch():
    """c 自身と下位は枝の中，別の枠の語は枝の外．"""
    assert E45_MODEL.in_branch(PARENT, "plantain", "banana") and E45_MODEL.in_branch(PARENT, "banana", "banana")
    assert not E45_MODEL.in_branch(PARENT, "banana_peel", "banana") and not E45_MODEL.in_branch(PARENT, None, "banana")


def test_restricted_choice():
    """枝の中で τ 以上の最も深いノードを選び，無ければ枝の根にする．"""
    pos = E45_MODEL.branch_positions(CHILDREN, POS, "banana")
    depth = np.array([1, 1, 2, 3, 2, 3])
    assert sorted(pos.tolist()) == [POS["banana"], POS["plantain"]]
    assert E45_MODEL.restricted_choice(np.array([.9, .1, .9, .2, .1, .1]), pos, depth, 0.05, POS["banana"]) == POS["plantain"]
    assert E45_MODEL.restricted_choice(np.array([.9, .1, .9, .01, .1, .1]), pos, depth, 0.05, POS["banana"]) == POS["banana"]


def test_apply_consistency():
    """m_coco が κ 以上で整合しない箱だけ替える．"""
    r = {"coco_mass": np.array([0.8, 0.1]), "alt_needed": np.array([True, True]), "out_sub": [("banana_peel.n.01", "x"), ("y.n.01", "y")],
         "alt_out_sub": [("banana.n.02", "banana"), ("z.n.01", "z")], "fine_mass": np.array([0.1, 0.2]), "alt_fine_mass": np.array([0.9, 0.3]),
         "coco_name": np.array([False, False]), "alt_coco_name": np.array([True, False])}
    out, n = E45_MODEL.apply_consistency([r], 0.5)
    assert n == 1 and out[0]["out_sub"][0][0] == "banana.n.02" and out[0]["out_sub"][1][0] == "y.n.01"
    assert out[0]["coco_name"].tolist() == [True, False]
    assert E45_MODEL.apply_consistency([r], np.inf)[1] == 0
