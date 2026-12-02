"""
ex040b：COCO の F値を下げない θ の選び方（order_078）．学習は行わない．

式6 の θ（COCO の名前の箱と80種類以外の名前の箱の組）を，dev の θ の探索結果から次の基準で選ぶ．
- open：dev の open F が最大（今の選び方）．
- keep：dev の COCO の F値が基準 − 0.005 以上の中で open F が最大（ex037 の keep と同じ幅）．
- keep0：dev の COCO の F値が基準以上の中で open F が最大．
基準は今の提案（alpha，open）の dev の COCO の F値．条件を満たす θ が無ければ COCO の F値が最大の θ を選ぶ．
"""
CRITERIA = {"open": None, "keep": 0.005, "keep0": 0.0}


def select_theta(curve, coco_ref, tol):
    """
    基準に従って θ の組を選ぶ．

    Args:
        curve (pd.DataFrame): dev の θ の探索結果（"theta_coco"，"theta_non"，"coco_f1"，"open_f1" の列を持つ）．
        coco_ref (float): 基準の dev の COCO の F値．
        tol (float | None): 許す COCO の F値の低下（None なら制約なし）．

    Returns:
        pd.Series: 選んだ行．
    """
    if tol is None:
        return curve.loc[curve.open_f1.idxmax()]
    ok = curve[curve.coco_f1 >= coco_ref - tol - 1e-12]
    if len(ok) == 0:
        return curve.loc[curve.coco_f1.idxmax()]
    return ok.loc[ok.open_f1.idxmax()]
