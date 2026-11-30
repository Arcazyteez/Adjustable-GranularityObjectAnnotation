"""ex037（order_072）の80種類の名前の対応付け，組ごとの物らしさ，LVIS の数え方，AUC，箱の分類のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np

EX037_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex037_theta_stage_fix")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX037_DIR)

import model as E37_MODEL  # noqa: E402
import train as E37_TRAIN  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX037_DIR)


def record():
    """2つの箱（0 は COCO の名前 person，1 は80種類以外の名前 pillow）と，COCO の正解1つ，80種類以外の正解は無し．"""
    return {"image_id": 1, "boxes": np.array([[0, 0, 100, 100], [200, 200, 240, 240]], float), "label": ["person", "bed"],
            "gt_boxes": np.array([[0, 0, 100, 100]], np.float32), "gt_labels": ["person"], "det_scores": np.array([0.5, 0.4]),
            "coco_mass": np.array([1.0, 0.5]), "fine_mass": np.array([1.0, 1.0]), "nonother": np.array([1.0, 1.0]),
            "vlm_yes": np.array([0.5, 0.5]), "vlm_conf": np.array([1.0, 0.25]), "coco_name": np.array([True, False]),
            "out_sub": [("person.n.01", "person"), ("pillow.n.01", "pillow")], "verif": np.array([True, False])}


def test_coco_answer_synset():
    """80種類のクラス名とその複数形は COCO の Synset になり，それ以外は None．"""
    assert E37_MODEL.coco_answer_synset("carrot") == "carrot.n.03"
    assert E37_MODEL.coco_answer_synset("Carrots") == "carrot.n.03"
    assert E37_MODEL.coco_answer_synset("pillow") is None
    assert E37_MODEL.coco_answer_synset("wheel") is None  # bicycle.n.01 の見出し語だが80種類のクラス名ではない
    assert E37_MODEL.answer_synset("carrot", True) == "carrot.n.03"


def test_group_score_uses_group_exponents():
    """COCO の名前の箱は COCO_EXPONENTS，80種類以外の名前の箱は指定した指数で求める．"""
    s = E37_MODEL.group_score(record(), (1, 0, 0, 0, 0, 1))
    assert np.allclose(s, [0.25 * 0.5, 0.4 * 0.25])


def test_verifiable():
    """名前に合うカテゴリ（同じか上位語）が確認済みなら確かめられる．出力なしや確認済みのカテゴリが無ければ確かめられない．"""
    assert E37_MODEL.verifiable("pillow.n.01", frozenset({"pillow.n.01"}))
    assert not E37_MODEL.verifiable("pillow.n.01", frozenset())
    assert not E37_MODEL.verifiable(None, frozenset({"pillow.n.01"}))


def test_open_counts_lvis_ignores_unverified():
    """正解に当たらず確かめられない80種類以外の名前の箱は，strict では数え，lvis では数えない．"""
    strict, lvis = E37_MODEL.open_counts_both([record()], [np.array([1.0, 1.0])], {1: []})
    assert strict[0, 0] == 1 and strict[0, 1] == 2 and lvis[0, 1] == 1
    r = record() | {"verif": np.array([True, True])}
    _, lvis = E37_MODEL.open_counts_both([r], [np.array([1.0, 1.0])], {1: []})
    assert lvis[0, 1] == 2


def test_auc():
    """正例が全て負例より大きければ 1，逆なら 0，片方が無ければ NaN．"""
    assert E37_TRAIN.auc(np.array([True, True, False]), np.array([3, 2, 1])) == 1.0
    assert E37_TRAIN.auc(np.array([True, False]), np.array([1, 2])) == 0.0
    assert np.isnan(E37_TRAIN.auc(np.array([True]), np.array([1])))


def test_classify_boxes():
    """COCO の正解に当たる箱は on_coco_gt，当たらず確かめられない箱は fp_unverified，θ で捨てた箱は kept が False．"""
    r = record()
    b = E37_TRAIN.classify_boxes([r], [np.array([1.0, 0.5])], [np.array([1.0, -0.1])], {1: []})
    assert list(b.cls) == ["on_coco_gt", "fp_unverified"] and list(b.kept) == [True, False]
    assert list(b.group) == ["coco", "non"]


def test_non_exponents_and_cond_name():
    """m_fine と m_nonother は同じ指数にし，条件名に全ての指数が入る．"""
    e = E37_TRAIN.non_exponents(2, 0, 1, 1, 2)
    assert e == [2, 0, 1, 1, 1, 2]
    assert E37_TRAIN.cond_name({"fix": True, "non": e}) == "fix1_o2_mc0_mf1_mn1_y1_c2"


def test_coco80_scores_drop_noncoco_named_boxes():
    """COCO F80 では，80種類以外の名前の箱を −∞ にして COCO の評価から除く．"""
    s = E37_TRAIN.coco80_scores([record()], [np.array([1.0, 1.0])])
    assert s[0][0] == 1.0 and np.isneginf(s[0][1])
