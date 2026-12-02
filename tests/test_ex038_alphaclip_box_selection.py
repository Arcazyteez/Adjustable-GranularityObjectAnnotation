"""ex038（order_073）の重複の除去のグループ，組ごとの物らしさ，θ の選択のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np
import pandas as pd

EX038_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex038_alphaclip_box_selection")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX038_DIR)

import model as E38_MODEL  # noqa: E402
import train as E38_TRAIN  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX038_DIR)


def record():
    """3つの箱（0 は bed，1 は bed とラベルされた枕（80種類以外の名前），2 は person）．"""
    return {"image_id": 1, "boxes": np.array([[0, 0, 100, 100], [10, 10, 40, 40], [50, 50, 90, 90]], float),
            "label": ["bed", "bed", "person"], "coco_name": np.array([True, False, True]),
            "out_sub": [("bed.n.01", "bed"), ("pillow.n.01", "pillow"), ("person.n.01", "person")],
            "det_scores": np.array([0.5, 0.4, 0.3]), "coco_mass": np.array([1.0, 0.25, 1.0]), "fine_mass": np.array([1.0, 0.5, 1.0]),
            "nonother": np.array([1.0, 1.0, 1.0])}


def test_dedup_groups_alpha_fine():
    """alpha_fine では，80種類以外の名前の箱だけ細かい名前でグループを作る．"""
    r = record()
    assert E38_MODEL.dedup_groups(r, "coco_label") == ["bed", "bed", "person"]
    assert E38_MODEL.dedup_groups(r, "alpha_fine") == ["bed", "non:pillow.n.01", "person"]


def test_alpha_fine_rescues_contained_box():
    """bed の箱に含まれる枕の箱は，coco_label では除かれ，alpha_fine では残る．"""
    r = record()
    s = np.array([1.0, 0.9, 0.8])
    assert list(np.isfinite(E38_MODEL.dedup_scores(r, s, "coco_label"))) == [True, False, True]
    assert list(np.isfinite(E38_MODEL.dedup_scores(r, s, "alpha_fine"))) == [True, True, True]


def test_group_score():
    """COCO の名前の箱は o²·m_coco·m_fine·m_nonother，80種類以外の名前の箱は指定した指数で求める．"""
    s = E38_MODEL.group_score(record(), (1, 0, 0, 0))
    assert np.allclose(s, [0.25, 0.4, 0.09])
    s = E38_MODEL.group_score(record(), (2, 1, 1, 0))
    assert np.isclose(s[1], 0.16 * 0.25 * 0.5)


def test_select_theta_constraints():
    """keep と keep80 は，それぞれの制約を満たす中で open F が最大の θ を選ぶ．"""
    curve = pd.DataFrame({"theta_coco": [0.1, 0.2, 0.3], "theta_non": [0.1, 0.2, 0.3], "coco_f1": [0.30, 0.40, 0.35],
                          "coco80_f1": [0.45, 0.30, 0.40], "open_f1": [0.35, 0.30, 0.33]})
    s = E38_TRAIN.select_theta(curve, {"coco_f1": 0.40, "coco80_f1": 0.40})
    assert s["strict"]["theta_coco"] == 0.1 and s["keep"]["theta_coco"] == 0.2 and s["keep80"]["theta_coco"] == 0.1


def test_cond_name():
    """条件名に重複の除去と全ての指数が入る．"""
    assert E38_TRAIN.cond_name({"dedup": "alpha_fine", "non": [1, 0, 1, 0]}) == "alpha_fine_o1_mc0_mf1_mn0"
