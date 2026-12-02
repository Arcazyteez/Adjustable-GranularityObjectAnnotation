"""
ex049a：前のスライドの τ ごとの内訳と今の手法の比較（order_093）．学習は行わない．

- 前：slides_2026C の10枚目（ex020 の E1_gt．正解の箱，Alpha-CLIP context1.5，T = 1，元の語彙，補正なし）．
- 今：今の提案（rules 語彙，crop，補正あり）．OWLv2 の全ての箱（θ で捨てない）を正解の物体に対応付け，対応した物体だけで数える．
- 内訳：細かくて正しい（exact + finer），粗いが正しい（coarse_correct），間違い（wrong），答えなし（none）．
"""
import numpy as np

TAUS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]       # 前のスライドと同じ τ
PARTS = {"fine_correct": ("exact", "finer"), "coarse_correct": ("coarse_correct",), "wrong": ("wrong",), "none": ("none",)}
OLD_COLUMNS = {"fine_correct": "finer_acc", "coarse_correct": "rate_coarse_correct", "wrong": "rate_wrong", "none": "rate_none"}


def breakdown(statuses):
    """
    判定の内訳の割合．

    Args:
        statuses (list[str]): 物体ごとの判定（"exact"，"finer"，"coarse_correct"，"wrong"，"none"）．

    Returns:
        dict[str, float]: PARTS の名前 → 割合（空なら nan）．
    """
    s = np.asarray(statuses)
    return {k: float(np.isin(s, v).mean()) if len(s) else float("nan") for k, v in PARTS.items()}
