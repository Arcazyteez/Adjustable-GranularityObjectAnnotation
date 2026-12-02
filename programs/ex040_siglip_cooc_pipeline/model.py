"""
ex040：SigLIP との組み合わせと VG の共起の補正を全体の流れで評価する（order_076）．学習は行わない．

各方法は，OWLv2@50 の箱ごとに「80種類の名前（式5）に使う確率 p_coarse」と「細かい名前（式4）に使う確率 p_fine」を作り，
ex030 の quantities_split（τ = 0.05，枠の名前は答えなし）で箱ごとの量にする．その後の式6 は今の採用のままである．

- alpha：ex030 の採用した組み合わせ（Alpha-CLIP ViT-B/16，プロンプトの使い分け，語の偏りの補正，person を下げる処理）．
- siglip：SigLIP SO400M の確率（T = SIGLIP_T）に person を下げる処理をかけ，p_coarse と p_fine の両方に使う（モデル1つ）．
- alpha_siglip：p_coarse は alpha，p_fine は alpha と siglip の幾何平均（重み ENSEMBLE_W）．
- +cooc：p_fine を VG の共起で補正する（λ は COOC_LAMBDA）．画像の COCO の物体は，その方法が出した80種類の名前のうち，
  80種類の確からしさ × OWLv2 のスコアが人の箱の基準（ex028 の theta_ref）以上の箱のクラスとする．
T，λ，w は ex039（report_075）で dev の正解の箱から選んだ値である．
"""
import numpy as np

from data import load_module

E39_MODEL = load_module("ex039")[1]
SIGLIP_T = 2.0
ENSEMBLE_W = 0.75
COOC_LAMBDA = {"alpha": 0.25, "siglip": 0.5, "alpha_siglip": 0.5}
METHODS = ["alpha", "alpha+cooc", "siglip", "siglip+cooc", "alpha_siglip", "alpha_siglip+cooc"]


def context_classes(labels, coco_mass, det_scores, theta_ref, coco_names):
    """
    画像の中の COCO の物体のクラス（80種類の確からしさ × OWLv2 のスコアが theta_ref 以上の箱の80種類の名前）．

    Args:
        labels (list[str]): 箱の80種類の名前（K）．
        coco_mass (np.ndarray): 80種類の確からしさ（K）．
        det_scores (np.ndarray): OWLv2 のスコア（K）．
        theta_ref (float): 基準．
        coco_names (list[str]): COCO の80クラスの名前（共起の回数の行の順）．

    Returns:
        list[int]: クラスの番号．
    """
    keep = np.asarray(coco_mass) * np.asarray(det_scores) >= theta_ref
    return sorted({coco_names.index(l) for l, k in zip(labels, keep) if k and l in coco_names})


def fine_probs(method, p_alpha_fine, p_siglip, q):
    """
    方法ごとの細かい名前に使う確率．

    Args:
        method (str): METHODS のいずれか．
        p_alpha_fine (np.ndarray | None): alpha の p_fine（K×W）．
        p_siglip (np.ndarray | None): siglip の確率（person を下げる処理の後，K×W）．
        q (np.ndarray | None): 共起の割合（W．None なら補正しない）．

    Returns:
        np.ndarray: 確率（K×W）．
    """
    base = method.replace("+cooc", "")
    p = {"alpha": p_alpha_fine, "siglip": p_siglip}.get(base)
    if base == "alpha_siglip":
        p = E39_MODEL.ensemble(p_alpha_fine, p_siglip, ENSEMBLE_W)
    if method.endswith("+cooc"):
        p = E39_MODEL.reweight(p, q, COOC_LAMBDA[base])
    return p
