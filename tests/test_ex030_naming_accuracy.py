"""ex030（order_064）の語の偏りの補正，枠の名前の扱い，同義語のテスト．"""
import os
import sys

import numpy as np

EX030_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex030_naming_accuracy")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX030_DIR)

import model as E30_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX030_DIR)


class ToyNamer:
    """枠 f（深さ1）の下に語 a，b がある木（ex020 の TreeNamer と同じ属性）．"""
    nodes = ["frame:f", "a.n.01", "b.n.01"]
    depth = np.array([1, 2, 2])
    children = {"root": ["frame:f"], "frame:f": ["a.n.01", "b.n.01"]}
    generic = frozenset({"frame:f"})


def test_calibrate():
    """η = 0 は変えず，η = 1 は平均確率で割って正規化する．"""
    p = np.array([[0.8, 0.2]])
    prior = np.array([0.8, 0.2])
    assert np.allclose(E30_MODEL.calibrate(p, prior, 0), p)
    assert np.allclose(E30_MODEL.calibrate(p, prior, 1), [[0.5, 0.5]])


def test_frame_rule():
    """枠の名前になった箱は，descend で枝の合計が最大の子に下ろし，abstain で答えなしにする．"""
    mass = np.array([[1.0, 0.03, 0.04], [1.0, 0.9, 0.1]])
    none, _ = E30_MODEL.name_with_frame_rule(ToyNamer, mass, 0.05, "none")
    assert none == ["frame:f", "a.n.01"]
    down, m = E30_MODEL.name_with_frame_rule(ToyNamer, mass, 0.05, "descend")
    assert down == ["b.n.01", "a.n.01"] and np.allclose(m, [0.04, 0.9])
    off, _ = E30_MODEL.name_with_frame_rule(ToyNamer, mass, 0.05, "abstain")
    assert off == [None, "a.n.01"]


def test_word_names_synonyms():
    """同義語を加える場合は，木の語を先頭に，重複しない WordNet の別名を最大2つ加える．"""
    tree = {"words": {"car.n.01": "car"}}
    assert E30_MODEL.word_names(tree, "car.n.01", False) == ["car"]
    names = E30_MODEL.word_names(tree, "car.n.01", True)
    assert names[0] == "car" and 1 < len(names) <= 3 and len({n.lower() for n in names}) == len(names)


def test_generic_nodes_include_frame_words():
    """枠のノードと，枠を定める Synset と同じ枠の直下の語（device.n.01 など）を枠の名前とし，COCO のクラスの語は除く．"""
    class Tree:
        tree = {"nodes": ["frame:device", "device.n.01", "drill.n.01", "frame:person", "person.n.01"],
                "parent": {"frame:device": "root", "device.n.01": "frame:device", "drill.n.01": "device.n.01",
                           "frame:person": "root", "person.n.01": "frame:person"}}
    g = E30_MODEL.generic_nodes(Tree())
    assert g == frozenset({"frame:device", "device.n.01", "frame:person"})        # COCO のクラスの person.n.01 は除く


def test_quantities_split_uses_both_probs(monkeypatch):
    """order_065：80種類の名前は p_coarse から，細かい名前は p_fine から取る．"""
    def fake(namer, p, tau, rule):
        tag = "c" if p[0, 0] == 1 else "f"
        return {k: tag for k in ("label", "top", "coco_mass", "fine_mass", "nonother", "out_sub", "coco_name", "mass")}
    monkeypatch.setattr(E30_MODEL, "quantities", fake)
    q = E30_MODEL.quantities_split(None, np.array([[1.0]]), np.array([[0.0]]), 0.05, "none")
    assert q["label"] == q["coco_mass"] == q["mass"] == "c"
    assert q["out_sub"] == q["fine_mass"] == q["nonother"] == q["coco_name"] == "f"
