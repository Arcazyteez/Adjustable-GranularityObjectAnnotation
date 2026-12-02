"""ex043（order_083）の語の木の語義の直し方のテスト（WordNet だけを使う）．"""
import os
import sys

EX043_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex043_vocab_sense_fix")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX043_DIR)

import model as E43_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX043_DIR)

COCO = {"banana": "banana.n.02", "mouse": "mouse.n.04", "person": "person.n.01"}
LVIS = {"mug": {"mug.n.04"}, "trunk": {"trunk.n.02"}, "kiwi fruit": {"kiwi.n.03"}}


def test_coco_rule():
    """COCO のクラス名と同じ語は，そのクラスの Synset にする．"""
    names = {E43_MODEL.norm(k): v for k, v in COCO.items()}
    assert E43_MODEL.fixed_sense("banana", "banana.n.01", names, LVIS) == ("banana.n.02", "coco")
    assert E43_MODEL.fixed_sense("mouse", "mouse.n.01", names, LVIS) == ("mouse.n.04", "coco")


def test_plant_food_rule():
    """植物の語義で，同じ語に果物・野菜の語義があればそれにする．"""
    t, rule = E43_MODEL.fixed_sense("kiwi", "chinese_gooseberry.n.01", {}, LVIS)
    assert rule == "plant_food" and E43_MODEL.ancestors(t) & set(E43_MODEL.EDIBLE)


def test_lvis_rule_and_veto():
    """LVIS の名前と一致し見出し語にあれば直す．VETO の語は直さない．"""
    assert E43_MODEL.fixed_sense("mug", "chump.n.01", {}, LVIS) == ("mug.n.04", "lvis")
    assert E43_MODEL.fixed_sense("trunk", "trunk.n.01", {}, LVIS) == ("trunk.n.01", None)


def test_remap_merges():
    """直した先が COCO のクラスと同じなら1つにまとめ，COCO の名前を使う．"""
    words = {"banana.n.01": "banana", "banana.n.02": "banana", "chump.n.01": "mug"}
    out, cnt, changes = E43_MODEL.remap_words(words, {"banana.n.01": 10, "banana.n.02": 3, "chump.n.01": 5}, COCO, LVIS)
    assert "banana.n.01" not in out and out["banana.n.02"] == "banana" and cnt["banana.n.02"] == 13
    assert out["mug.n.04"] == "mug" and {c["word"] for c in changes} == {"banana", "mug"}
