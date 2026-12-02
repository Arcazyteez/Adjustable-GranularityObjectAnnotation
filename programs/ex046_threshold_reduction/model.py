"""
ex046：今の提案の閾値を減らす（後ろ向きの削減，order_088）．学習は行わない．

部品（COMPONENTS）ごとに「今の値」と「外した値」を持つ．状態は部品 → 今の値を使うか（True）の辞書で表す．
後ろ向きの削減：外しても dev の METRICS のどれもが full より TOL を超えて下がらない部品のうち，最も影響の小さい（最大の低下が
最小の）ものを外す．これを繰り返し，どれを外しても許容幅を超えたら止める．
"""
COMPONENTS = {
    "P": "person を下げる処理（4つの値）",
    "eta": "細かい名前の偏りの補正 η = 0.25（外すと 0）",
    "lam": "共起の補正 λ = 0.25（外すと 0）",
    "E": "式6 の指数 (2, 1, 1, 1)（外すと (1, 1, 1, 1)）",
    "Theta": "θ を2つ（外すと1つ）",
}
METRICS = ["open_f1", "sub_hF", "coco80_f1"]
TOL = 0.005


def state_name(state):
    """
    状態の名前（残っている部品を並べる．全て外せば "none"）．

    Args:
        state (dict[str, bool]): 部品 → 使うか．

    Returns:
        str: 名前（例："P+eta+lam+E+Theta"）．
    """
    on = [c for c in COMPONENTS if state[c]]
    return "+".join(on) if on else "none"


def max_drop(metrics, full):
    """
    full からの dev の指標の低下の最大．

    Args:
        metrics (dict[str, float]): 指標．
        full (dict[str, float]): full の指標．

    Returns:
        float: METRICS の (full − 指標) の最大．
    """
    return max(full[m] - metrics[m] for m in METRICS)


def choose_removal(candidates, full, tol=TOL):
    """
    外す部品を選ぶ．

    Args:
        candidates (dict[str, dict[str, float]]): 外す部品 → 外した状態の dev の指標．
        full (dict[str, float]): full の dev の指標．
        tol (float): 許容幅．

    Returns:
        str | None: 外す部品（許容幅に収まるものが無ければ None）．
    """
    ok = {c: max_drop(m, full) for c, m in candidates.items() if max_drop(m, full) <= tol}
    return min(ok, key=ok.get) if ok else None
