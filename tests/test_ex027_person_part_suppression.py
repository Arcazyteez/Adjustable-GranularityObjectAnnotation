"""ex027（order_061）の人の一部や持ち物の箱の判定と person の確率を下げる処理のテスト．"""
import os
import sys

import numpy as np

EX027_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex027_person_part_suppression")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX027_DIR)

import data as E27_DATA  # noqa: E402
import model as E27_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX027_DIR)


def test_part_mask_contain_and_area():
    """人の箱の中の小さい箱だけを対象にし，外の箱，大きい箱，人の箱が無い箱は対象にしない．"""
    person = np.array([[0, 0, 100, 200]], float)
    boxes = np.array([[10, 150, 30, 190], [150, 0, 170, 20], [0, 0, 100, 190], [10, 150, 30, 190]], float)
    persons = [person, person, person, np.zeros((0, 4))]
    assert E27_MODEL.part_mask(boxes, persons, 0.9, 0.5).tolist() == [True, False, False, False]


def test_suppress_person_renormalizes():
    """対象の箱だけ person の語に λ を掛け，和を1に戻す．"""
    p = np.array([[0.6, 0.4], [0.6, 0.4]])
    out = E27_MODEL.suppress_person(p, np.array([True, False]), np.array([True, False]), 0.0)
    assert np.allclose(out, [[0.0, 1.0], [0.6, 0.4]])
    out = E27_MODEL.suppress_person(p, np.array([True, False]), np.array([True, False]), 0.5)
    assert np.allclose(out[0], [0.3 / 0.7, 0.4 / 0.7])


def test_person_boxes_excludes_self():
    """COCO の物体では自分自身の person の箱を除き，80種類以外の物体では全ての person の箱を使う．"""
    d = {"coco": {"boxes": {1: np.array([[0, 0, 10, 10], [5, 5, 50, 50], [0, 0, 3, 3]], float)},
                  "classes": {1: ["person", "person", "cup"]}},
         "noncoco": {"boxes": {1: np.array([[1, 1, 2, 2]], float)}}}
    coco = E27_DATA.person_boxes(d, "coco", 1)
    assert [len(x) for x in coco] == [1, 1, 2]
    assert len(E27_DATA.person_boxes(d, "noncoco", 1)[0]) == 2


def test_person_like_mask_gate():
    """order_062：枠 person の確率の合計が G 以上の箱を人らしいとし，G = None なら全て人らしくないとする．"""
    p = np.array([[0.6, 0.4], [0.2, 0.8]])
    words = np.array([True, False])
    assert E27_MODEL.person_like_mask(p, words, 0.5).tolist() == [True, False]
    assert E27_MODEL.person_like_mask(p, words, None).tolist() == [False, False]
