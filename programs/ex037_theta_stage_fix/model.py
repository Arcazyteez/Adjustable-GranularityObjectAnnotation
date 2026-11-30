"""
ex037：θ の段階で80種類以外の物体の箱が捨てられる原因の修正（order_072）．学習は行わない．

ex036（report_071）の段階B の最良（重複の除去と θ の組は視覚言語モデルの名前，物らしさは o²·m_coco·m_fine·m_nonother·y·c）に対して，
分析で分かった次の3つを直す．

- coco_answer_synset：視覚言語モデルが80種類の名前（"carrot"，"book" など）で答えても，物の意味を優先する語義の対応付け（ex035 の new）は
  COCO とは別の語義（carrot.n.01 など）を選ぶことがあり，その箱が80種類以外の箱として扱われていた．答えが80種類のクラス名
  （複数形を含む）なら，COCO の Synset にする．
- group_score：80種類以外の名前の箱では，m_coco（80種類のどれかに見える度合い）が正しい箱と誤りの箱を分けない（dev の AUC 0.46）．
  そこで，物らしさを箱の組ごとに変える．COCO の名前の箱は ex036 の最良のまま，80種類以外の名前の箱は
  o^a·m_coco^b·m_fine^g·m_nonother^d·y^e·c^f とする．
- verifiable：LVIS の数え方（federated）．80種類以外の名前で正解に当たらない箱は，その名前に合う LVIS のカテゴリが
  その画像で確認済みのときだけ誤りに数える．COCO の名前の箱は，COCO の注釈が80種類を全て注釈しているため常に数える．
"""
import functools

import numpy as np
from nltk.corpus import wordnet as wn

from data import load_module

E17_TRAIN = load_module("ex017")[2]
E20_DATA = load_module("ex020")[0]
E23_TRAIN = load_module("ex023")[2]
E29_MODEL = load_module("ex029")[1]
E35_MODEL = load_module("ex035")[1]
CORRECT = frozenset({"exact", "finer", "coarse_correct"})
COCO_EXPONENTS = (2, 1, 1, 1, 1, 1)  # ex036 の最良：o²·m_coco·m_fine·m_nonother·y·c


@functools.lru_cache(maxsize=None)
def coco_lemma_map():
    """
    80種類のクラス名から COCO の Synset への対応．
    （Synset の見出し語も含めると，bicycle.n.01 の見出し語 "wheel" のように車輪の答えが自転車になる誤りが起きたため，クラス名だけにする）

    Returns:
        dict[str, str]: 語（小文字，空白は "_"）→ COCO の Synset 名．
    """
    return {name.lower().replace(" ", "_"): syn for name, syn in E20_DATA.class_synsets().items()}


def coco_answer_synset(answer):
    """
    答えが80種類のクラス名（複数形を含む）なら COCO の Synset．

    Args:
        answer (str): 視覚言語モデルの答え．

    Returns:
        str | None: COCO の Synset 名（当てはまらなければ None）．
    """
    key = answer.strip().lower().replace(" ", "_")
    m = coco_lemma_map()
    if key in m:
        return m[key]
    base = wn.morphy(key, wn.NOUN) if key else None
    return m.get(base) if base else None


def answer_synset(answer, fix):
    """
    答えの語義（ex035 の new．fix なら80種類の名前を COCO の Synset にする）．

    Args:
        answer (str): 視覚言語モデルの答え．
        fix (bool): 80種類の名前の対応付けを直すか．

    Returns:
        str | None: Synset 名．
    """
    if fix:
        syn = coco_answer_synset(answer)
        if syn:
            return syn
    return E35_MODEL.first_object_sense(answer)


def factor_score(record, exponents):
    """
    物らしさ o^a·m_coco^b·m_fine^g·m_nonother^d·y^e·c^f．

    Args:
        record (dict): 箱ごとの量（"det_scores"，"coco_mass"，"fine_mass"，"nonother"，"vlm_yes"，"vlm_conf"）．
        exponents (tuple[float]): (a, b, g, d, e, f)．

    Returns:
        np.ndarray: スコア（K，float64）．
    """
    s = E29_MODEL.combined_score(record, exponents[:4])
    for key, e in (("vlm_yes", exponents[4]), ("vlm_conf", exponents[5])):
        if e:
            s = s * np.power(np.clip(record[key], 0, 1).astype(np.float64), e)
    return s


def group_score(record, non_exponents):
    """
    箱の組ごとの物らしさ（COCO の名前の箱は COCO_EXPONENTS，80種類以外の名前の箱は non_exponents）．

    Args:
        record (dict): 箱ごとの量（"coco_name" を含む）．
        non_exponents (tuple[float]): 80種類以外の名前の箱の (a, b, g, d, e, f)．

    Returns:
        np.ndarray: スコア（K，float64）．
    """
    return np.where(np.asarray(record["coco_name"], bool), factor_score(record, COCO_EXPONENTS),
                    factor_score(record, non_exponents))


@functools.lru_cache(maxsize=None)
def compatible(pred, category):
    """
    出力の語義が LVIS のカテゴリの正しい名前か（ex023 の instance_score が exact，finer，coarse_correct）．

    Args:
        pred (str): 出力の Synset 名．
        category (str): LVIS のカテゴリの Synset 名．

    Returns:
        bool: 正しい名前なら True．
    """
    return E23_TRAIN.instance_score(pred, category)["status"] in CORRECT


def verifiable(pred, verified):
    """
    その画像で，出力の名前が正しいかを LVIS の注釈で確かめられるか（名前に合うカテゴリが確認済みか）．

    Args:
        pred (str | None): 出力の Synset 名．
        verified (frozenset[str]): data の lvis_verified の画像の値．

    Returns:
        bool: 確かめられるなら True（出力なしは False）．
    """
    return pred is not None and any(compatible(pred, c) for c in verified)


def open_counts_both(records, scores, noncoco):
    """
    open F の画像ごとの計数を，今の数え方（strict）と LVIS の数え方（lvis）で求める（ex026 の open_counts と同じ対応付け）．

    Args:
        records (list[dict]): 箱ごとの量（"verif"（K，bool）：誤りに数えるか．COCO の名前の箱は True）．
        scores (list[np.ndarray]): 画像ごとのスコア（0 以上を残す）．
        noncoco (dict[int, list[dict]]): ex023 の noncoco_instances の戻り値．

    Returns:
        tuple[np.ndarray, np.ndarray]: strict と lvis の計数（どちらも N×7：正しい箱，数える箱，正解の数，COCO の正しい箱，COCO の正解，
            80種類以外の正しい箱，80種類以外の正解）．
    """
    strict, lvis = [], []
    for r, s in zip(records, scores):
        if r["image_id"] not in noncoco:
            continue
        keep = np.where(s >= 0)[0]
        non = noncoco[r["image_id"]]
        gt = np.concatenate([np.asarray(r["gt_boxes"], np.float32).reshape(-1, 4),
                             np.array([g["box"] for g in non], np.float32).reshape(-1, 4)])
        n_coco = len(r["gt_labels"])
        iou = E17_TRAIN.box_iou(np.asarray(r["boxes"])[keep], gt)
        allowed = np.zeros(iou.shape, bool)
        for p, g in zip(*np.where(iou >= 0.5)):
            k = keep[p]
            if g < n_coco:
                allowed[p, g] = r["label"][k] == r["gt_labels"][g]
            else:
                pred = r["out_sub"][k][0]
                allowed[p, g] = pred is not None and compatible(pred, non[g - n_coco]["synset"])
        pairs = E17_TRAIN.greedy_match(iou, list(np.argsort(-r["det_scores"][keep], kind="stable")), allowed=allowed)
        tp_coco = sum(g < n_coco for g in pairs.values())
        unmatched = [k for p, k in enumerate(keep) if p not in pairs]
        n_counted = len(pairs) + int(np.sum([r["verif"][k] for k in unmatched])) if unmatched else len(pairs)
        row = [len(pairs), len(keep), len(gt), tp_coco, n_coco, len(pairs) - tp_coco, len(non)]
        strict.append(row)
        lvis.append(row[:1] + [n_counted] + row[2:])
    return np.array(strict, np.float64).reshape(-1, 7), np.array(lvis, np.float64).reshape(-1, 7)
