"""ex024（order_058）の Alpha-CLIP の入力の混合と切り替えのテスト．"""
import os
import sys

import numpy as np

EX024_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex024_alphaclip_input_mix")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX024_DIR)

import data as E24_DATA  # noqa: E402
import model as E24_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX024_DIR)


def test_box_areas():
    """xyxy の箱の面積．"""
    assert np.allclose(E24_DATA.box_areas([[0, 0, 10, 20], [5, 5, 6, 6]]), [200, 1])


def test_combine_single_and_mix():
    """single はそのまま，mix は重み付きの平均で，行の和は1のまま．"""
    a, b = np.array([[0.8, 0.2]]), np.array([[0.2, 0.8]])
    probs, areas = {"crop": a, "full": b}, np.array([10.0])
    assert np.allclose(E24_MODEL.combine({"kind": "single", "a": "crop"}, probs, areas), a)
    mixed = E24_MODEL.combine({"kind": "mix", "a": "crop", "b": "full", "w": 0.25}, probs, areas)
    assert np.allclose(mixed, [[0.35, 0.65]]) and np.allclose(mixed.sum(1), 1)


def test_combine_switch_by_size():
    """面積が 32² 未満の箱だけ別の入力の確率を使う．"""
    a, b = np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 1.0]])
    areas = np.array([E24_DATA.SMALL_AREA - 1, E24_DATA.SMALL_AREA])
    out = E24_MODEL.combine({"kind": "switch", "a": "crop", "b": "full"}, {"crop": a, "full": b}, areas)
    assert np.allclose(out, [[0.0, 1.0], [1.0, 0.0]])
