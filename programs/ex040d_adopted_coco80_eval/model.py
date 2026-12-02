"""
ex040d：採用した方法を COCO F80 でも評価する（order_080）．学習は行わない．

COCO の F値は残した全ての箱を80種類のラベルの予測として数えるため，80種類以外の名前の箱を残すと必ず誤りが増える．
COCO F80 は，80種類以外の名前の箱を「80種類のどれでもない」という出力とみなし，COCO の評価から除く（ex037 の coco80_scores と同じ）．
"""
import numpy as np

PREVIOUS = "alpha"  # 前の提案（ex030 の採用）
ADOPTED = "alpha+cooc_non_l0.25"  # 採用した方法（ex040a，order_080）


def coco80_scores(records, scores):
    """
    80種類の名前の箱だけを残したスコア（80種類以外の名前の箱は −∞）．

    Args:
        records (list[dict]): 箱ごとの量（"coco_name"：細かい名前が COCO の80クラスの枝の中か，K，bool）．
        scores (list[np.ndarray]): θ の後のスコア（画像ごとに K）．

    Returns:
        list[np.ndarray]: スコア（画像ごとに K）．
    """
    return [np.where(np.asarray(r["coco_name"], bool), x, -np.inf) for r, x in zip(records, scores)]
