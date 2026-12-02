"""ex048（order_091）の文字の一致の評価（緩い評価）のテスト（WordNet だけを使う）．"""
import os
import sys

EX048_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex048_word_match_eval")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX048_DIR)

import model as E48_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX048_DIR)


def exact_only(gt):
    """正解の synset と同じときだけ exact とする簡単な判定．"""
    return lambda p: "none" if p is None else ("exact" if p == gt else "wrong")


def test_word_senses():
    """同じ文字の名詞の意味を全て返す（空白は下線にする）．"""
    assert "mouse.n.01" in E48_MODEL.word_senses("mouse") and "mouse.n.04" in E48_MODEL.word_senses("mouse")
    assert "ballplayer.n.01" in E48_MODEL.word_senses("baseball player")
    assert E48_MODEL.word_senses("") == ()


def test_lenient_mouse():
    """ネズミの意味で出しても，正解がパソコンのマウスなら緩い評価では正しい．"""
    strict, lenient, sense = E48_MODEL.lenient_status(exact_only("mouse.n.04"), "mouse.n.01", "mouse")
    assert (strict, lenient, sense) == ("wrong", "exact", "mouse.n.04")


def test_lenient_keeps_real_errors():
    """語が違う誤りと出力なしは緩い評価でも変わらない．"""
    assert E48_MODEL.lenient_status(exact_only("mouse.n.04"), "cat.n.01", "cat")[1] == "wrong"
    assert E48_MODEL.lenient_status(exact_only("mouse.n.04"), None, "")[1] == "none"


def test_accuracy_and_paired():
    """正解率と，同じ物体の差の検定（差は b − a）．"""
    assert E48_MODEL.accuracy(["exact", "wrong", "finer", "none"]) == 0.5
    diff, p = E48_MODEL.paired_diff_p([1, 1, 2, 2], [False, False, True, False], [True, False, True, False], n_boot=200)
    assert diff == 0.25 and 0.0 <= p <= 1.0
    lo, hi = E48_MODEL.bootstrap_ci([1, 2, 3], [True, False, True], n_boot=200)
    assert 0.0 <= lo <= hi <= 1.0
