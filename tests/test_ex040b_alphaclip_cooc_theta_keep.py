"""ex040b（order_078）の COCO の F値を下げない θ の選び方のテスト（モデルは読み込まない）．"""
import os
import sys

import pandas as pd

EX040B_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex040b_alphaclip_cooc_theta_keep")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX040B_DIR)

import model as E40B_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX040B_DIR)

CURVE = pd.DataFrame({"theta_coco": [0.1, 0.2, 0.3], "theta_non": [0.1, 0.2, 0.3],
                      "coco_f1": [0.36, 0.37, 0.38], "open_f1": [0.30, 0.29, 0.28]})


def test_select_open():
    """制約なしなら open F が最大の行を選ぶ．"""
    assert E40B_MODEL.select_theta(CURVE, 0.38, None).theta_coco == 0.1


def test_select_keep():
    """COCO の F値が基準 − 幅 以上の中で open F が最大の行を選ぶ．"""
    assert E40B_MODEL.select_theta(CURVE, 0.375, 0.005).theta_coco == 0.2
    assert E40B_MODEL.select_theta(CURVE, 0.38, 0.0).theta_coco == 0.3


def test_select_fallback():
    """条件を満たす行が無ければ COCO の F値が最大の行を選ぶ．"""
    assert E40B_MODEL.select_theta(CURVE, 0.40, 0.0).theta_coco == 0.3
