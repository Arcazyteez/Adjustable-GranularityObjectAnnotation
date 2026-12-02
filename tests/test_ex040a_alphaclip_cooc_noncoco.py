"""ex040a（order_077）の80種類以外の名前の箱だけを共起で補正する処理のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX040A_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex040a_alphaclip_cooc_noncoco")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX040A_DIR)

import model as E40A_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX040A_DIR)


def test_gated_fine_probs():
    """80種類の名前の箱は変えず，80種類以外の名前の箱だけ共起の多い語の確率を上げる．"""
    p = np.array([[0.8, 0.2], [0.8, 0.2]])
    q = np.array([0.0, 1.0])
    out = E40A_MODEL.gated_fine_probs(p, q, 0.5, np.array([True, False]))
    assert np.allclose(out[0], p[0])
    assert out[1, 1] > p[1, 1] and np.isclose(out[1].sum(), 1)
    assert np.allclose(p, [[0.8, 0.2], [0.8, 0.2]])  # 入力は書き換えない


def test_gated_fine_probs_all_coco():
    """全ての箱が80種類の名前なら何も変えない．"""
    p = np.array([[0.6, 0.4]])
    assert np.allclose(E40A_MODEL.gated_fine_probs(p, np.array([1.0, 0.0]), 1.0, np.array([True])), p)


def test_method_name():
    """λ を短く書いた方法の名前．"""
    assert E40A_MODEL.method_name(0.25) == "alpha+cooc_non_l0.25"
    assert E40A_MODEL.method_name(1.0) == "alpha+cooc_non_l1"
