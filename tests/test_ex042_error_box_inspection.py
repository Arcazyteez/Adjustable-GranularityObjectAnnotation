"""ex042（order_082）の80種類以外の名前の箱の群分けと抽出のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np
import pandas as pd

EX042_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex042_error_box_inspection")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX042_DIR)

import model as E42_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX042_DIR)


def test_noncoco_group():
    """名前も正しく当たれば T，当たるが名前が違えば C，COCO の物体に当たれば O，どれにも当たらなければ B．"""
    g = E42_MODEL.noncoco_group
    assert g(np.array([0.6]), np.array([0.0]), np.array([True])) == "T"
    assert g(np.array([0.6]), np.array([0.0]), np.array([False])) == "C"
    assert g(np.array([0.2]), np.array([0.7]), np.array([False])) == "O"
    assert g(np.array([0.2]), np.array([0.1]), np.array([False])) == "B"
    assert g(np.zeros(0), np.zeros(0), np.zeros(0, bool)) == "B"


def test_sample():
    """群ごとに決まった数だけ選び，T，O は選ばない．同じ seed なら同じ箱を選ぶ．"""
    t = pd.DataFrame({"group": ["A"] * 50 + ["B"] * 40 + ["C"] * 10 + ["T"] * 5, "v": range(105)})
    a, b = E42_MODEL.sample(t, 0), E42_MODEL.sample(t, 0)
    assert a.group.value_counts().to_dict() == {"A": 40, "B": 30, "C": 10}
    assert a.v.tolist() == b.v.tolist()
