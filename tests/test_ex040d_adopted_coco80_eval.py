"""ex040d（order_080）の COCO F80 のスコアのテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX040D_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex040d_adopted_coco80_eval")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX040D_DIR)

import model as E40D_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX040D_DIR)


def test_coco80_scores():
    """80種類以外の名前の箱だけ −∞ にし，80種類の名前の箱のスコアは変えない．"""
    out = E40D_MODEL.coco80_scores([{"coco_name": [True, False, True]}], [np.array([0.5, 0.9, -np.inf])])
    assert out[0][0] == 0.5 and np.isneginf(out[0][1]) and np.isneginf(out[0][2])
