"""ex026（order_060）の式6 の判定のスコア，θ の分割，open F のテスト．"""
import os
import sys

import numpy as np

EX026_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex026_open_rejection_hybrid")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX026_DIR)

import train as E26  # noqa: E402
import model as E26_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX026_DIR)


def test_is_coco_name():
    """COCO のクラスとその下位語は True，それ以外と出力なしは False．"""
    coco = frozenset({"person.n.01", "dog.n.01"})
    assert E26_MODEL.is_coco_name("person.n.01", coco)
    assert E26_MODEL.is_coco_name("skateboarder.n.01", coco)
    assert not E26_MODEL.is_coco_name("faucet.n.01", coco)
    assert not E26_MODEL.is_coco_name(None, coco)


def test_effective_scores_split_theta():
    """COCO の名前の箱と，それ以外の箱で別の θ を引き，−∞ の箱は残さない．"""
    record = {"coco_name": np.array([True, False, False])}
    scores = np.array([0.5, 0.5, -np.inf])
    out = E26_MODEL.effective_scores(record, scores, 0.6, 0.4)
    assert out[0] < 0 and out[1] > 0 and np.isneginf(out[2])
    assert np.all(E26_MODEL.effective_scores(record, np.array([0.1, 0.1, 0.1]), -np.inf, -np.inf) > 0)


def test_open_counts_name_must_be_correct():
    """箱は名前が正しい正解にだけ対応する（COCO は80種類の名前，80種類以外は細かい名前）．"""
    record = {"image_id": 1, "gt_boxes": np.array([[0, 0, 10, 10]], np.float32), "gt_labels": ["dog"],
              "boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]], np.float32),
              "det_scores": np.array([0.9, 0.8, 0.7], np.float32), "label": ["dog", "cup", "cup"],
              "out_sub": [("dog.n.01", "dog"), ("faucet.n.01", "faucet"), ("dog.n.01", "dog")]}
    noncoco = {1: [{"box": [20, 20, 30, 30], "synset": "faucet.n.01"}, {"box": [40, 40, 50, 50], "synset": "faucet.n.01"}]}
    c = E26.open_counts([record], [np.array([1.0, 1.0, 1.0])], noncoco)
    assert c.tolist() == [[2, 3, 3, 1, 1, 1, 2]]
    m = E26.open_metrics(c)
    assert np.isclose(m["open_precision"], 2 / 3) and np.isclose(m["open_recall_noncoco"], 0.5)


def test_f_from_counts():
    """COCO の計数（N×6）と open の計数（N×7）から F値を求める．"""
    coco = np.array([[0, 0, 0, 1, 2, 2]], float)
    assert np.isclose(E26.f_from_counts(coco, "coco"), 0.5)
    op = np.array([[1, 2, 2, 0, 0, 0, 0]], float)
    assert np.isclose(E26.f_from_counts(op, "open"), 0.5)
