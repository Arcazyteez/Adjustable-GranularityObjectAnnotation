"""ex044a（order_085）の短い文での意味の選択のテスト（WordNet だけを使う．モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX044A_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex044a_vocab_simple_rules")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX044A_DIR)

import model as E44A_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX044A_DIR)


def test_short_prompts():
    """意味ごとに上位語を使った文をテンプレートの数だけ作る．"""
    words, senses = E44A_MODEL.short_prompts("banana", ["banana.n.01", "banana.n.02"])
    assert len(words) == len(E44A_MODEL.WORD_TEMPLATES) and len(senses) == 2
    assert senses[1][0] == "a photo of a banana, a kind of edible fruit."
    assert "herb" in senses[0][0]


def test_mean_feature_and_agrees():
    """平均の特徴は長さ1．一致の判定は除外した語なら LVIS の意味を選ばないこと．"""
    m = E44A_MODEL.mean_feature(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.isclose(np.linalg.norm(m), 1.0)
    assert E44A_MODEL.agrees("a.n.01", "a.n.01", False) and not E44A_MODEL.agrees("b.n.01", "a.n.01", False)
    assert E44A_MODEL.agrees("b.n.01", "a.n.01", True) and not E44A_MODEL.agrees("a.n.01", "a.n.01", True)
