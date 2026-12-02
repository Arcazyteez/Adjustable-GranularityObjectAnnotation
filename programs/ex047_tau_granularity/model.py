"""
ex047：τ による名前の細かさの変化（order_090）．学習は行わない．

- 細かさ：残した箱の名前の WordNet での深さ（根からの最短の段数）の平均と，答えなしの割合（name_stats）．
- 定性の例：τ を大きい順に並べたとき，名前が上位語から下位語へつながったまま3つ以上に変わる箱を選ぶ（pick_example）．
"""
import functools

import numpy as np
from nltk.corpus import wordnet as wn

TAUS = [0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]


@functools.lru_cache(maxsize=None)
def wordnet_depth(synset_name):
    """
    WordNet での深さ（根からの最短の段数）．

    Args:
        synset_name (str): Synset 名．

    Returns:
        int: 深さ．
    """
    return wn.synset(synset_name).min_depth()


def name_stats(names):
    """
    名前の細かさ．

    Args:
        names (list[str | None]): 残した箱の名前の Synset 名（答えなしは None）．

    Returns:
        dict: "n"，"abstain_rate"，"mean_wn_depth"．
    """
    named = [n for n in names if n]
    return {"n": len(names), "abstain_rate": 1 - len(named) / max(len(names), 1),
            "mean_wn_depth": float(np.mean([wordnet_depth(n) for n in named])) if named else float("nan")}


@functools.lru_cache(maxsize=None)
def is_ancestor(upper, lower):
    """
    upper が lower の上位語（同じものを含む）か．

    Args:
        upper (str): Synset 名．
        lower (str): Synset 名．

    Returns:
        bool: 上位語なら True．
    """
    return upper == lower or any(upper == a.name() for p in wn.synset(lower).hypernym_paths() for a in p)


def chain_score(chain):
    """
    τ を大きい順に並べた名前の列が，上位語から下位語へつながっているときの異なる名前の数（つながらなければ 0）．

    Args:
        chain (list[str | None]): τ の大きい順の名前．

    Returns:
        int: 異なる名前の数．
    """
    named = [n for n in chain if n]
    if len(named) < 2:
        return 0
    if not all(is_ancestor(a, b) for a, b in zip(named, named[1:])):
        return 0
    return len(set(named))


def pick_example(chains, scores):
    """
    定性の例にする箱を選ぶ（異なる名前の数が最大，同じなら scores が最大）．

    Args:
        chains (dict[tuple, list[str | None]]): (画像ID，箱の番号) → τ の大きい順の名前．
        scores (dict[tuple, float]): (画像ID，箱の番号) → 同じ数のときの優先度（例：箱の面積）．

    Returns:
        tuple | None: 選んだ (画像ID，箱の番号)（3つ以上の名前につながる箱が無ければ None）．
    """
    best = max(chains, key=lambda k: (chain_score(chains[k]), scores.get(k, 0)), default=None)
    return best if best is not None and chain_score(chains[best]) >= 3 else None
