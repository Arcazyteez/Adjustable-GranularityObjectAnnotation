"""ex049（order_092）の2つの τ の指標の表のテスト．"""
import os
import sys

EX049_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex049_final_tau_eval")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX049_DIR)

import model as E49_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX049_DIR)


def test_diff_rows():
    """両方にある指標だけを，差（新 − 旧）付きで並べる．"""
    rows = E49_MODEL.diff_rows({"f1": 0.3, "sub_hF": 0.5, "x": 1}, {"f1": 0.4, "sub_hF": 0.45}, "test")
    assert [r["metric"] for r in rows] == ["f1", "sub_hF"]
    assert abs(rows[0]["diff"] - 0.1) < 1e-12 and abs(rows[1]["diff"] + 0.05) < 1e-12


def test_default_tau():
    """新しい既定の τ は 0.1．"""
    assert (E49_MODEL.OLD_TAU, E49_MODEL.NEW_TAU) == (0.05, 0.1)
    assert len(E49_MODEL.PIPELINE) == 6
