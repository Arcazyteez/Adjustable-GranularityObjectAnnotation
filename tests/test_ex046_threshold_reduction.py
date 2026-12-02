"""ex046（order_088）の後ろ向きの削減の判断のテスト（モデルは読み込まない）．"""
import os
import sys

EX046_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex046_threshold_reduction")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX046_DIR)

import model as E46_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX046_DIR)

FULL = {"open_f1": 0.30, "sub_hF": 0.55, "coco80_f1": 0.36}


def test_state_name():
    """残っている部品を並べ，全て外せば none．"""
    assert E46_MODEL.state_name({c: True for c in E46_MODEL.COMPONENTS}) == "P+eta+lam+E+Theta"
    assert E46_MODEL.state_name({c: False for c in E46_MODEL.COMPONENTS}) == "none"


def test_choose_removal():
    """許容幅に収まる中で最大の低下が最小の部品を選ぶ．どれも超えれば None．上がる場合も選べる．"""
    cands = {"P": {"open_f1": 0.298, "sub_hF": 0.55, "coco80_f1": 0.36},
             "E": {"open_f1": 0.301, "sub_hF": 0.551, "coco80_f1": 0.36},
             "lam": {"open_f1": 0.30, "sub_hF": 0.53, "coco80_f1": 0.36}}
    assert E46_MODEL.choose_removal(cands, FULL) == "E"
    assert E46_MODEL.choose_removal({"lam": cands["lam"]}, FULL) is None
