"""ex040c（order_079）の dev での λ の選び方のテスト（モデルは読み込まない）．"""
import os
import sys

import pandas as pd

EX040C_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex040c_alphaclip_cooc_theta_fine")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX040C_DIR)

import model as E40C_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX040C_DIR)


def test_choose_by_dev():
    """指定した選び方・候補の数の dev の中で，対象の方法のうち open F が最大のものを選ぶ（test と他の方法は見ない）．"""
    df = pd.DataFrame({"method": ["a", "b", "b", "c", "a"], "criterion": ["keep0"] * 4 + ["open"], "n_theta": [30] * 5,
                       "split": ["dev", "dev", "test", "dev", "dev"], "open_f1": [0.2, 0.25, 0.9, 0.99, 0.5]})
    assert E40C_MODEL.choose_by_dev(df, "keep0", 30, ["a", "b"]) == "b"
