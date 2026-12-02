"""ex040（order_076）の画像の中の COCO の物体と，方法ごとの細かい名前の確率のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX040_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex040_siglip_cooc_pipeline")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX040_DIR)

import model as E40_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX040_DIR)


def test_context_classes():
    """80種類の確からしさ × OWLv2 のスコアが基準以上の箱のクラスだけを，重複なく番号で返す．"""
    out = E40_MODEL.context_classes(["bed", "person", "bed", "cat"], np.array([1.0, 0.1, 0.9, 1.0]), np.array([0.5, 0.5, 0.5, 0.1]),
                                    0.2, ["person", "bed", "cat"])
    assert out == [1]


def test_fine_probs():
    """alpha と siglip はそれぞれの確率，alpha_siglip は幾何平均，+cooc は共起で補正する．"""
    pa, ps = np.array([[0.8, 0.2]]), np.array([[0.2, 0.8]])
    assert np.allclose(E40_MODEL.fine_probs("alpha", pa, ps, None), pa)
    assert np.allclose(E40_MODEL.fine_probs("siglip", pa, ps, None), ps)
    e = E40_MODEL.fine_probs("alpha_siglip", pa, ps, None)
    assert e[0, 1] > 0.5 and np.isclose(e.sum(), 1)
    c = E40_MODEL.fine_probs("alpha+cooc", pa, ps, np.array([0.0, 1.0]))
    assert c[0, 1] > pa[0, 1]
