"""ex023（order_057）の非COCO物体の命名の評価のテスト．"""
import os
import sys

import numpy as np

EX023_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex023_lvis_noncoco_naming")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX023_DIR)

import train as E23  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX023_DIR)


def test_instance_score_status():
    """正解と一致，正解より細かい，粗いが正しい，間違い，出力なしを区別する．"""
    gt = "skater.n.01"
    assert E23.instance_score("skater.n.01", gt)["status"] == "exact"
    assert E23.instance_score("skateboarder.n.01", gt)["status"] == "finer"
    assert E23.instance_score("athlete.n.01", gt)["status"] == "coarse_correct"
    assert E23.instance_score("dog.n.01", gt)["status"] == "wrong"
    assert E23.instance_score(None, gt)["status"] == "none"


def test_instance_score_counts():
    """一致すれば |P∩G| = |P| = |G|，出力なしは |P| = 0 で |G| は正解の集合の大きさ．"""
    r = E23.instance_score("skater.n.01", "skater.n.01")
    assert r["inter"] == r["n_pred"] == r["n_gt"] > 0
    r = E23.instance_score(None, "skater.n.01")
    assert r["inter"] == r["n_pred"] == 0 and r["n_gt"] > 0


def test_evaluate_rates():
    """出力が無い正解は none として数え，割合の和は1になる．"""
    instances = {1: [{"synset": "skater.n.01", "name": "skater"}, {"synset": "dog.n.01", "name": "dog"}]}
    m, counts, rows = E23.evaluate(instances, {1: {0: ("skater.n.01", "skater")}}, keep_rows=True)
    assert m["n_instances"] == 2 and m["n_exact"] == 1 and m["n_none"] == 1
    assert np.isclose(sum(m[f"rate_{k}"] for k in E23.STATUSES), 1.0)
    assert counts.shape == (1, 3) and len(rows) == 2


def test_pipeline_outputs_matching():
    """IoU 0.5 以上の箱だけを対応付け，θ 未満の箱は使わない．"""
    source = [{"image_id": 1, "boxes": np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32),
               "det_scores": np.array([0.9, 0.8], np.float32), "out_sub": [("a.n.01", "a"), ("b.n.01", "b")]}]
    instances = {1: [{"box": [0, 0, 10, 10]}, {"box": [50, 50, 60, 60]}, {"box": [100, 100, 110, 110]}]}
    outs, per_image = E23.pipeline_outputs(source, instances, None, None)
    assert outs[1] == {0: ("a.n.01", "a"), 1: ("b.n.01", "b")} and per_image == 2
    outs, per_image = E23.pipeline_outputs(source, instances, [np.array([0.9, 0.1])], 0.5)
    assert outs[1] == {0: ("a.n.01", "a")} and per_image == 1
