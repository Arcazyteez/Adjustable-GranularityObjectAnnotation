"""
ex040c：θ の候補を細かくした COCO の F値を下げない θ の選び方（order_079）．学習は行わない．

θ の候補は，式6 の2つの θ（COCO の名前の箱と80種類以外の名前の箱）それぞれについて dev のスコアの N_THETA 個の分位点と −∞
（ex026 の theta_candidates）．θ の選び方は ex040b の CRITERIA と select_theta をそのまま使う．
"""
N_THETAS = [15, 30, 50]


def choose_by_dev(df, criterion, n_theta, candidates):
    """
    1つの θ の選び方と候補の数について，dev の open F が最大の方法（λ）を選ぶ．

    Args:
        df (pd.DataFrame): "method"，"criterion"，"n_theta"，"split"，"open_f1" の列を持つ表．
        criterion (str): θ の選び方．
        n_theta (int): θ の候補の数．
        candidates (list[str]): 選ぶ対象の方法．

    Returns:
        str: 選んだ方法．
    """
    d = df[(df.criterion == criterion) & (df.n_theta == n_theta) & (df.split == "dev") & df.method.isin(candidates)]
    return d.loc[d.open_f1.idxmax(), "method"]
