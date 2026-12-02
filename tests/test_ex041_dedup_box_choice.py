"""ex041（order_081）の重複の除去の箱の選び方と誤りの分類のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX041_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex041_dedup_box_choice")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX041_DIR)

import model as E41_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX041_DIR)

# 0：小さくスコアの高い箱，1：0 を含む大きい箱（IoU 0.5 以上），2：別の物体，3：0 と重なるが別のクラス
BOXES = np.array([[10, 10, 50, 50], [5, 5, 55, 55], [100, 100, 140, 140], [10, 10, 50, 50]], float)
GROUPS = ["cup", "cup", "cup", "bowl"]
SCORES = np.array([0.9, 0.5, 0.8, 0.7])


def test_score_rule():
    """score はスコアの高い箱を残し，箱の位置を変えない．グループが違えば重なっても残す．"""
    keep, boxes = E41_MODEL.dedup_boxes(BOXES, GROUPS, SCORES, "score")
    assert keep.tolist() == [True, False, True, True]
    assert np.allclose(boxes, BOXES)


def test_largest_union_wbf():
    """largest は組で一番大きい箱，union は外側の箱，wbf はスコアの重みの平均の位置にする．"""
    _, b = E41_MODEL.dedup_boxes(BOXES, GROUPS, SCORES, "largest")
    assert np.allclose(b[0], [5, 5, 55, 55]) and np.allclose(b[2], BOXES[2])
    _, b = E41_MODEL.dedup_boxes(BOXES, GROUPS, SCORES, "union")
    assert np.allclose(b[0], [5, 5, 55, 55])
    _, b = E41_MODEL.dedup_boxes(BOXES, GROUPS, SCORES, "wbf")
    assert np.allclose(b[0], (BOXES[0] * 0.9 + BOXES[1] * 0.5) / 1.4)


def test_score_area():
    """score_area は κ が大きいと大きい箱を優先して残す．κ = 0 は score と同じ．"""
    scores = np.array([0.9, 0.7, 0.8, 0.7])  # 面積は 1600 と 2500：0.9 × 1600 < 0.7 × 2500
    keep, _ = E41_MODEL.dedup_boxes(BOXES, GROUPS, scores, "score_area", 1.0)
    assert keep.tolist() == [False, True, True, True]
    keep0, _ = E41_MODEL.dedup_boxes(BOXES, GROUPS, scores, "score_area", 0.0)
    assert keep0.tolist() == [True, False, True, True]


def test_classify_box():
    """正解，重複，クラスの間違い，物体の一部，大きすぎる箱，背景を分ける．"""
    gt, labels = np.array([[0, 0, 100, 100]], float), ["cup"]
    none = np.zeros((0, 4))
    c = E41_MODEL.classify_box
    assert c(np.array([0, 0, 100, 100.]), "cup", True, gt, labels, {0}, none) == "correct"
    assert c(np.array([0, 0, 90, 100.]), "cup", False, gt, labels, {0}, none) == "duplicate"
    assert c(np.array([0, 0, 90, 100.]), "bowl", False, gt, labels, set(), none) == "wrong_class"
    assert c(np.array([10, 10, 40, 40.]), "cup", False, gt, labels, set(), none) == "part"
    assert c(np.array([0, 0, 300, 300.]), "cup", False, gt, labels, set(), none) == "too_large"
    assert c(np.array([500, 500, 600, 600.]), "cup", False, gt, labels, set(), none) == "background"
