"""ex028（order_062）の全体の流れでの人の箱の選び方と処理のテスト．"""
import os
import sys

import numpy as np

EX028_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex028_person_part_pipeline")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX028_DIR)

import model as E28_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX028_DIR)


def test_reference_persons():
    """person と名前が付き，スコアが θ 以上の箱だけを人の箱とし，自分自身は除く．"""
    boxes = np.array([[0, 0, 100, 200], [10, 10, 20, 20], [0, 0, 50, 50]], float)
    refs = E28_MODEL.reference_persons(boxes, ["person", "cup", "person"], np.array([0.5, 0.9, 0.01]), 0.1)
    assert [len(r) for r in refs] == [0, 1, 1]


def test_suppressed_probs_only_inside_person():
    """人の箱の中の小さい箱だけ person の確率を下げ，人らしい箱（G 以上）は下げない．"""
    boxes = np.array([[10, 150, 30, 190], [10, 150, 30, 190]], float)
    refs = [np.array([[0, 0, 100, 200]], float)] * 2
    p = np.array([[0.4, 0.6], [0.9, 0.1]])
    words = np.array([True, False])
    q, mask = E28_MODEL.suppressed_probs(p, boxes, refs, words, (0.9, 0.5, 0.0, 0.5))
    assert mask.tolist() == [True, False]
    assert np.allclose(q, [[0.0, 1.0], [0.9, 0.1]])
