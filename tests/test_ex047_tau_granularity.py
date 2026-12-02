"""ex047（order_090）の名前の細かさと定性の例の選び方のテスト（WordNet だけを使う）．"""
import os
import sys

EX047_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex047_tau_granularity")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX047_DIR)

import model as E47_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX047_DIR)


def test_name_stats():
    """答えなしの割合と，答えのある名前の WordNet の深さの平均．"""
    s = E47_MODEL.name_stats(["dog.n.01", None, "animal.n.01", None])
    assert s["abstain_rate"] == 0.5
    assert s["mean_wn_depth"] == (E47_MODEL.wordnet_depth("dog.n.01") + E47_MODEL.wordnet_depth("animal.n.01")) / 2


def test_chain_and_pick():
    """上位語から下位語へつながる列だけを数え，3つ以上の名前の箱を選ぶ．"""
    good = ["animal.n.01", "animal.n.01", "dog.n.01", "german_shepherd.n.01"]
    bad = ["dog.n.01", "cat.n.01"]
    assert E47_MODEL.chain_score(good) == 3 and E47_MODEL.chain_score(bad) == 0
    assert E47_MODEL.pick_example({(1, 0): good, (2, 0): bad}, {(1, 0): 0.5}) == (1, 0)
    assert E47_MODEL.pick_example({(2, 0): bad}, {}) is None
