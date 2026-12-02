"""
ex046a：閾値を減らした形を，dev と test の入れ替えと厳しい許容幅で確かめる（order_089）．学習は行わない．

後ろ向きの削減の過程（段ごとに選んだ部品と最大の低下）から，許容幅ごとに外せる部品を求め，両方の向きで外せた部品だけを
外す（結果を見る前に決めた採用の規則）．
"""
TOLS = [0.005, 0.003]
ADOPT_TOL = 0.003


def removed_within(path, tol):
    """
    後ろ向きの削減の過程のうち，選んだ部品の最大の低下が tol 以下の段までに外した部品．

    Args:
        path (list[tuple[str, float]]): 段ごとの (選んだ部品，最大の低下)（段の順．許容幅 0.005 で行ったもの）．
        tol (float): 許容幅．

    Returns:
        list[str]: 外した部品（外した順）．
    """
    out = []
    for comp, drop in path:
        if drop > tol:
            break
        out.append(comp)
    return out


def adopted_removals(paths, tol=ADOPT_TOL):
    """
    全ての向きで外せた部品．

    Args:
        paths (dict[str, list[tuple[str, float]]]): 向き → 削減の過程．
        tol (float): 許容幅．

    Returns:
        list[str]: 外す部品．
    """
    sets = [set(removed_within(p, tol)) for p in paths.values()]
    return sorted(set.intersection(*sets)) if sets else []
