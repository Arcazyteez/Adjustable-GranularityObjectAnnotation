"""ex029（order_063）の式6 のスコアの組み合わせと重複の除去のグループのテスト．"""
import os
import sys

import numpy as np

EX029_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex029_judge_score_combination")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX029_DIR)

import model as E29_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX029_DIR)

RECORD = {"det_scores": np.array([0.5, 0.2]), "coco_mass": np.array([0.8, 0.1]), "fine_mass": np.array([0.4, 0.5]),
          "nonother": np.array([0.9, 1.0]), "label": ["person", "cup"], "coco_name": np.array([True, False]),
          "boxes": np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)}


def test_exponents_include_current_score():
    """21通りの指数に今の式6（α = β = 1，γ = δ = 0）が含まれ，β + γ + δ ≥ 1．"""
    assert len(E29_MODEL.EXPONENTS) == 21 and (1, 1, 0, 0) in E29_MODEL.EXPONENTS
    assert all(b + g + d >= 1 for _, b, g, d in E29_MODEL.EXPONENTS)


def test_combined_score():
    """指数が0の量は掛けず，指数の通りに掛け合わせる．"""
    assert np.allclose(E29_MODEL.combined_score(RECORD, (1, 1, 0, 0)), [0.4, 0.02])
    assert np.allclose(E29_MODEL.combined_score(RECORD, (2, 0, 1, 1)), [0.25 * 0.4 * 0.9, 0.04 * 0.5 * 1.0])


def test_dedup_groups():
    """noncoco_agnostic では80種類以外の名前の箱を1つのグループにする．"""
    assert E29_MODEL.dedup_groups(RECORD, "coco_label") == ["person", "cup"]
    assert E29_MODEL.dedup_groups(RECORD, "noncoco_agnostic") == ["person", E29_MODEL.NONCOCO_GROUP]
