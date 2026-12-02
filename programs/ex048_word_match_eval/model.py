"""
ex048：文字の一致の評価（緩い評価，order_091）．学習は行わない．

- 厳しい評価（今まで）：出した synset が正解の synset と同じか，その上位語・下位語なら正しい（exact，finer，coarse_correct）．
- 緩い評価（文字の一致）：出した語（表示の語）の文字が同じ WordNet の名詞の意味（synset）のどれか1つで，厳しい評価が正しい
  なら正しい．例：mouse をネズミ（mouse.n.01）の意味で出しても，正解がパソコンのマウス（mouse.n.04）なら正しい．
- 名前の正解率だけに使う（hF は上位語のつながりが意味で決まるため，厳しい評価のままとする）．
"""
import functools

import numpy as np
from nltk.corpus import wordnet as wn

CORRECT = ("exact", "finer", "coarse_correct")
RANK = {"exact": 3, "finer": 2, "coarse_correct": 1, "wrong": 0, "none": -1}   # 意味の中で最も良い判定を選ぶ順


@functools.lru_cache(maxsize=None)
def word_senses(word):
    """
    語の文字が同じ WordNet の名詞の意味（synset）．

    Args:
        word (str): 表示の語（空白を含んでよい）．

    Returns:
        tuple[str]: Synset 名（WordNet の順）．語が空なら空．
    """
    if not word:
        return ()
    return tuple(s.name() for s in wn.synsets(word.strip().lower().replace(" ", "_"), pos=wn.NOUN))


def lenient_status(score_fn, pred, word):
    """
    1つの物体の緩い評価（出した synset と，同じ文字の全ての意味の中で最も良い判定）．

    Args:
        score_fn (Callable[[str | None], str]): synset 名 → 厳しい評価の判定（"exact" など）．
        pred (str | None): 出した synset 名（出力なしは None）．
        word (str): 表示の語．

    Returns:
        tuple[str, str, str | None]: 厳しい判定，緩い判定，緩い判定を与えた意味（厳しい評価で既に正しいなら pred）．
    """
    strict = score_fn(pred)
    if pred is None or strict in CORRECT:
        return strict, strict, pred
    best, sense = strict, pred
    for s in word_senses(word):
        st = score_fn(s)
        if RANK[st] > RANK[best]:
            best, sense = st, s
    return strict, best, sense


def accuracy(statuses):
    """
    名前の正解率（正しい判定の割合）．

    Args:
        statuses (list[str]): 判定．

    Returns:
        float: 正解率（空なら nan）．
    """
    return float(np.mean([s in CORRECT for s in statuses])) if statuses else float("nan")


def bootstrap_ci(image_ids, correct, n_boot=1000, seed=0):
    """
    画像単位のブートストラップによる正解率の 95% 信頼区間．

    Args:
        image_ids (list[int]): 物体ごとの画像ID．
        correct (list[bool]): 物体ごとに正しいか．
        n_boot (int): 反復の回数．
        seed (int): 乱数の seed．

    Returns:
        tuple[float, float]: 下限，上限．
    """
    ids = np.asarray(image_ids)
    c = np.asarray(correct, float)
    images = np.unique(ids)
    hits = np.array([c[ids == i].sum() for i in images])
    totals = np.array([(ids == i).sum() for i in images])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(images), (n_boot, len(images)))
    acc = hits[idx].sum(1) / np.maximum(totals[idx].sum(1), 1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def paired_diff_p(image_ids, a, b, n_boot=1000, seed=0):
    """
    同じ物体の2つの評価の正解率の差（b − a）と，画像単位の対応のあるブートストラップの両側 p 値．

    Args:
        image_ids (list[int]): 物体ごとの画像ID．
        a (list[bool]): 基準の評価で正しいか．
        b (list[bool]): 比べる評価で正しいか．
        n_boot (int): 反復の回数．
        seed (int): 乱数の seed．

    Returns:
        tuple[float, float]: 差，p 値．
    """
    ids = np.asarray(image_ids)
    d = np.asarray(b, float) - np.asarray(a, float)
    images = np.unique(ids)
    sums = np.array([d[ids == i].sum() for i in images])
    totals = np.array([(ids == i).sum() for i in images])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(images), (n_boot, len(images)))
    boot = sums[idx].sum(1) / np.maximum(totals[idx].sum(1), 1)
    diff = float(d.mean()) if len(d) else float("nan")
    p = 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))
    return diff, float(min(p, 1.0))
