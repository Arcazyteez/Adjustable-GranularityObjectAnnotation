"""ex032（order_067）の80種類以外の物体の名前の間違いの原因の判定のテスト．"""
import os
import sys

import numpy as np

EX032_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex032_noncoco_error_analysis")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX032_DIR)

import model as E32_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX032_DIR)

BASE = {"status": "wrong", "coverage": "exact", "rank": 50.0, "person_frame": False, "inside_person": False, "common_depth": 3}


def test_cause_order():
    """正しい物体，答えなし，辞書に無い，Top-5，人の持ち物，似た物，それ以外の順に判定する．"""
    assert E32_MODEL.cause_of(BASE | {"status": "finer"}) == "correct"
    assert E32_MODEL.cause_of(BASE | {"status": "none"}) == "no_answer"
    assert E32_MODEL.cause_of(BASE | {"coverage": "none", "rank": 1.0}) == "vocab_missing"
    assert E32_MODEL.cause_of(BASE | {"rank": 3.0, "person_frame": True, "inside_person": True}) == "lost_in_tree"
    assert E32_MODEL.cause_of(BASE | {"person_frame": True, "inside_person": True}) == "person_part"
    assert E32_MODEL.cause_of(BASE | {"person_frame": True}) == "unrecognized"
    assert E32_MODEL.cause_of(BASE | {"common_depth": 8}) == "near_miss"
    assert E32_MODEL.cause_of(BASE) == "unrecognized"


def test_gt_rank():
    """確率の降順の順位（1から），辞書に無い場合は NaN．"""
    p = np.array([0.1, 0.5, 0.4])
    assert E32_MODEL.gt_rank(p, 1) == 1 and E32_MODEL.gt_rank(p, 0) == 3
    assert np.isnan(E32_MODEL.gt_rank(p, None))


def test_common_depth_and_border():
    """近い物どうしは共通の上位語が深く，遠い物は浅い．画像の端に接する箱を判定する．"""
    assert E32_MODEL.common_depth("boot.n.01", "shoe.n.01") > E32_MODEL.common_depth("boot.n.01", "apple.n.01")
    assert E32_MODEL.common_depth(None, "shoe.n.01") == -1
    assert E32_MODEL.touches_border([0, 10, 20, 30], 100, 100) and not E32_MODEL.touches_border([10, 10, 20, 30], 100, 100)
