"""ex036（order_071）の答えの確からしさ，重複の除去のグループ，物らしさ，θ の選択，失う段階の集計のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

EX036_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex036_noncoco_box_selection")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX036_DIR)

import model as E36_MODEL  # noqa: E402
import train as E36_TRAIN  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX036_DIR)


def record():
    """3つの箱の量（0 と 1 は COCO のラベル bed，2 は person）．"""
    return {"image_id": 1, "boxes": np.array([[0, 0, 100, 100], [10, 10, 40, 40], [50, 50, 90, 90]], float),
            "label": ["bed", "bed", "person"], "det_scores": np.array([0.5, 0.4, 0.3]), "coco_mass": np.array([1.0, 1.0, 1.0]),
            "fine_mass": np.array([1.0, 1.0, 1.0]), "nonother": np.array([1.0, 1.0, 1.0]),
            "alpha_sub": [("bed.n.01", "bed"), ("bed.n.01", "bed"), ("person.n.01", "person")],
            "alpha_coco": np.array([True, True, True]), "vlm_syn": ["bed.n.01", "pillow.n.01", "new_jersey.n.01"],
            "vlm_coco": np.array([True, False, False]), "vlm_yes": np.array([0.5, 1.0, 0.2]), "vlm_conf": np.array([1.0, 0.5, 1.0])}


def test_sequence_prob_stops_at_eos():
    """確からしさは最初の終わりの記号までの確率の幾何平均で，その後の詰め物を含めない．"""
    lp = np.log(np.array([0.5, 0.5, 1e-9]))
    assert np.isclose(E36_MODEL.sequence_prob(lp, np.array([3, 9, 0]), {9}), 0.5)
    assert np.isclose(E36_MODEL.sequence_prob(np.log(np.array([0.25, 1.0])), np.array([3, 4]), {9}), 0.5)


def test_dedup_groups_keep_coco_label_for_coco_boxes():
    """vlm では，視覚言語モデルの名前が COCO のクラスでない箱だけ，その名前でグループを作る．"""
    r = record()
    assert E36_MODEL.dedup_groups(r, "coco_label") == ["bed", "bed", "person"]
    assert E36_MODEL.dedup_groups(r, "alpha_fine") == ["bed", "bed", "person"]
    assert E36_MODEL.dedup_groups(r, "vlm") == ["bed", "non:pillow.n.01", "non:new_jersey.n.01"]


def test_dedup_vlm_rescues_contained_box():
    """bed の箱に含まれる枕の箱は，coco_label では除かれ，vlm では残る．"""
    r = record()
    s = np.array([1.0, 0.9, 0.8])
    assert list(np.isfinite(E36_MODEL.dedup_scores(r, s, "coco_label"))) == [True, False, True]
    assert list(np.isfinite(E36_MODEL.dedup_scores(r, s, "vlm"))) == [True, True, True]


def test_judge_score_factors_and_gate():
    """y と c を掛け，gate では物の意味でない答え（地名）の箱を 0 にする．"""
    r = record()
    assert np.allclose(E36_MODEL.judge_score(r, "adopted", 0, 0, False), [0.25, 0.16, 0.09])
    assert np.allclose(E36_MODEL.judge_score(r, "owl", 1, 1, False), [0.125, 0.08, 0.018])
    assert np.allclose(E36_MODEL.judge_score(r, "adopted", 0, 0, True), [0.25, 0.16, 0.0])


def test_yes_question_uses_bbox_coordinates():
    """yes/no の質問は，名前の質問と同じ座標を使う．"""
    img = Image.new("RGB", (640, 480))
    _, q_name = E36_MODEL.E34_MODEL.make_input(img, [10, 20, 100, 200], "bbox")
    _, q_yes = E36_MODEL.yes_question(img, [10, 20, 100, 200])
    assert q_name[q_name.index("["):q_name.index("]") + 1] in q_yes and q_yes.endswith("Answer yes or no.")


def test_select_theta_coco_keep():
    """coco_keep は，COCO の F値が基準から COCO_TOL 以上下がる θ を選ばない．"""
    curve = pd.DataFrame({"theta_coco": [0.1, 0.2], "theta_non": [0.1, 0.2], "coco_f1": [0.30, 0.40], "open_f1": [0.35, 0.33]})
    s = E36_TRAIN.select_theta(curve, 0.40)
    assert s["open"]["theta_coco"] == 0.1 and s["coco_keep"]["theta_coco"] == 0.2


def test_loss_stages():
    """全ての箱，重複の除去の後，θ の後の順に，囲めた正解の割合が減る．"""
    r = record()
    noncoco = {1: [{"box": [10, 10, 40, 40]}, {"box": [200, 200, 300, 300]}]}
    raw = [np.array([1.0, -np.inf, 0.5])]
    out = E36_TRAIN.loss_stages([r], raw, [np.array([1.0, -np.inf, -0.1])], noncoco)
    assert out["cover_all"] == 0.5 and out["cover_dedup"] == 0.0 and out["boxes_dedup"] == 2 and out["boxes_theta"] == 1
