"""ex044（order_084）の手作業なしの語彙の直し方のテスト（WordNet だけを使う．モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX044_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex044_vocab_auto_sense")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX044_DIR)

import model as E44_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX044_DIR)


def test_boxable():
    """物は囲める．目に見えない意味，場所，部屋は囲めない．"""
    assert E44_MODEL.boxable("banana.n.02") and E44_MODEL.boxable("mug.n.04")
    assert not E44_MODEL.boxable("love.n.01")
    assert not E44_MODEL.boxable("new_jersey.n.01")
    assert not E44_MODEL.boxable("bathroom.n.01")


def test_candidate_senses():
    """元の意味を先頭にし，複数形の語は単数形の意味も候補にする．"""
    c = E44_MODEL.candidate_senses("bananas", "banana.n.01")
    assert c[0] == "banana.n.01" and "banana.n.02" in c


def test_candidate_senses_main_only():
    """主な名前の意味だけにすると，語が別名にすぎない意味（kiwi → ニュージーランド人）は候補にしない．"""
    c = E44_MODEL.candidate_senses("kiwi", "chinese_gooseberry.n.01", main_only=True)
    assert c[0] == "chinese_gooseberry.n.01" and "new_zealander.n.01" not in c and "kiwi.n.03" in c


def test_choose_senses():
    """最も近い意味を選ぶ．B を使うと囲めない意味は選ばない．候補が残らなければ None．"""
    word = np.array([1.0, 0.0])
    feats = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert E44_MODEL.choose_senses(word, feats, ["love.n.01", "mug.n.04"], False) == "love.n.01"
    assert E44_MODEL.choose_senses(word, feats, ["love.n.01", "mug.n.04"], True) == "mug.n.04"
    assert E44_MODEL.choose_senses(word, feats[:1], ["love.n.01"], True) is None


def test_merge_words():
    """COCO のクラスと同じ意味になった語はまとめ，None の語は除く．"""
    words = {"banana.n.01": "banana", "banana.n.02": "banana", "love.n.01": "love"}
    out, cnt = E44_MODEL.merge_words({"banana.n.01": "banana.n.02", "love.n.01": None}, words,
                                     {"banana.n.01": 10, "banana.n.02": 2, "love.n.01": 5}, {"banana": "banana.n.02"})
    assert out == {"banana.n.02": "banana"} and cnt["banana.n.02"] == 12
