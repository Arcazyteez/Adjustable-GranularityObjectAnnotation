"""
ex040a：Alpha-CLIP だけで，共起の補正を80種類以外の名前の箱に限る（order_077）．学習は行わない．

ex040 の alpha+cooc は全ての箱の細かい名前の確率 p_fine を VG の共起で補正したため，人の箱に衣類の語が付くなど，
COCO の物体の細かい名前（hF）を悪くした．本実験では，補正前の細かい名前（式4）が COCO の80クラスの枝の外にある箱
（答えなしを含む）だけ p_fine を補正し，それ以外の箱は補正しない．80種類の名前（式5，p_coarse）は補正しない．
"""
import numpy as np

from data import load_module

E39_MODEL = load_module("ex039")[1]
LAMBDAS = [0.25, 0.5, 1.0]  # 0.25 は ex039 で dev の正解の箱から選んだ値．箱を絞る分，強めた値も比べる


def method_name(lam):
    """
    80種類以外の名前の箱だけを補正する方法の名前．

    Args:
        lam (float): λ．

    Returns:
        str: 方法の名前．
    """
    return f"alpha+cooc_non_l{lam:g}"


def gated_fine_probs(p_fine, q, lam, coco_name):
    """
    80種類以外の名前の箱だけ細かい名前の確率を共起で補正する．

    Args:
        p_fine (np.ndarray): 細かい名前に使う確率（K×W）．
        q (np.ndarray): 共起の割合（W）．
        lam (float): λ．
        coco_name (np.ndarray): 補正前の細かい名前が COCO の80クラスの枝の中か（K，bool）．

    Returns:
        np.ndarray: 確率（K×W）．
    """
    out = np.array(p_fine, copy=True)
    non = ~np.asarray(coco_name, bool)
    if non.any():
        out[non] = E39_MODEL.reweight(out[non], q, lam)
    return out
