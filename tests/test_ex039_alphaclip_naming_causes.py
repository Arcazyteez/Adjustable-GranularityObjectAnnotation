"""ex039（order_075）の語の文，順位，共起の補正，幾何平均，ブートストラップのテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX039_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex039_alphaclip_naming_causes")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX039_DIR)

import model as E39_MODEL  # noqa: E402
import train as E39_TRAIN  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX039_DIR)


def test_prompt_text():
    """single は今の文，hypernym は上位語，gloss は定義文を加える．"""
    assert E39_MODEL.prompt_text("pillow", "pillow.n.01", "single") == "a photo of a pillow"
    assert E39_MODEL.prompt_text("pillow", "pillow.n.01", "hypernym") == "a photo of a pillow, a kind of cushion"
    assert E39_MODEL.prompt_text("pillow", "pillow.n.01", "gloss").startswith("a photo of a pillow, a cushion")


def test_ranks():
    """順位は確率の降順で1から数え，辞書に無い正解は NaN．"""
    p = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    r = E39_MODEL.ranks(p, [1, None])
    assert r[0] == 2 and np.isnan(r[1])


def test_cooc_prior_and_reweight():
    """q は画像のクラスの中での最大の割合で，λ = 0 なら確率は変わらず，λ > 0 なら一緒に写る語が上がる．"""
    C, N = np.array([[10.0, 0.0], [0.0, 5.0]]), np.array([10.0, 10.0])
    q = E39_MODEL.cooc_prior(C, N, [0, 1])
    assert np.allclose(q, [1.0, 0.5])
    assert E39_MODEL.cooc_prior(C, N, []) is None
    p = np.array([[0.4, 0.6]])
    assert np.allclose(E39_MODEL.reweight(p, q, 0.0), p)
    assert E39_MODEL.reweight(p, np.array([1.0, 0.0]), 1.0)[0, 0] > 0.99


def test_ensemble():
    """w = 0 なら1つ目，w = 1 なら2つ目の確率になり，和は1．"""
    a, b = np.array([[0.8, 0.2]]), np.array([[0.2, 0.8]])
    assert np.allclose(E39_MODEL.ensemble(a, b, 0.0), a, atol=1e-6)
    assert np.allclose(E39_MODEL.ensemble(a, b, 1.0), b, atol=1e-6)
    assert np.allclose(E39_MODEL.ensemble(a, b, 0.5), [[0.5, 0.5]], atol=1e-6)


def test_bootstrap():
    """差は正しさの平均の差で，全て同じなら p 値は1．"""
    a = np.array([True, False, False, False])
    b = np.array([True, True, False, False])
    out = E39_TRAIN.bootstrap(a, b)
    assert np.isclose(out["diff"], 0.25)
    assert E39_TRAIN.bootstrap(a, a)["p_value"] == 1.0
