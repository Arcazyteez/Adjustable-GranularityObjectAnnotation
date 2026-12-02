"""
ex044a：簡単な規則だけの語彙と，短い文での意味の選択（order_085）．学習は行わない．

- rules 語彙：ex043 の規則のうち coco と plant_food だけで語の意味を直す（LVIS の名前を渡さないので lvis の規則は働かない．
  手作業の除外 VETO は lvis の規則にだけ使うので関係しない）．
- 短い文での意味の選択：語だけの文（WORD_TEMPLATES）と，意味ごとの上位語を使った文（SENSE_TEMPLATES）をそれぞれ
  テンプレートで平均し，最も近い意味を選ぶ．ex044 の辞書の説明文の代わり．
"""
import numpy as np
from nltk.corpus import wordnet as wn

WORD_TEMPLATES = ["a photo of a {w}.", "a {w}.", "a close-up photo of a {w}."]
SENSE_TEMPLATES = ["a photo of a {w}, a kind of {h}.", "a {w}, which is a {h}.", "a photo of a {h} called {w}."]


def hypernym_name(synset_name):
    """
    意味の上位語の名前（最初の上位語の最初の見出し語．上位語が無ければ見出し語そのもの）．

    Args:
        synset_name (str): Synset 名．

    Returns:
        str: 上位語の名前（"_" は空白）．
    """
    s = wn.synset(synset_name)
    h = (s.hypernyms() or s.instance_hypernyms() or [s])[0]
    return h.lemmas()[0].name().replace("_", " ")


def short_prompts(word, senses):
    """
    語だけの文と，意味ごとの上位語を使った短い文．

    Args:
        word (str): 語．
        senses (list[str]): Synset 名（S）．

    Returns:
        tuple[list[str], list[list[str]]]: 語の文（テンプレートの数），意味ごとの文（S × テンプレートの数）．
    """
    return ([t.format(w=word) for t in WORD_TEMPLATES],
            [[t.format(w=word, h=hypernym_name(s)) for t in SENSE_TEMPLATES] for s in senses])


def mean_feature(feats):
    """
    テンプレートの特徴の平均（正規化）．

    Args:
        feats (np.ndarray): 特徴（T×D）．

    Returns:
        np.ndarray: 平均の特徴（D）．
    """
    m = np.asarray(feats).mean(axis=0)
    return m / max(np.linalg.norm(m), 1e-12)


def agrees(choice, candidate, vetoed):
    """
    選んだ意味が Claude の判断（ex043）と一致するか．直した語は直した先の意味と同じなら，除外した語は LVIS の意味を
    選ばなければ一致とする（ex044 の agreement と同じ）．

    Args:
        choice (str | None): 選んだ意味．
        candidate (str): ex043 の規則が示した意味．
        vetoed (bool): Claude が除外した語か．

    Returns:
        bool: 一致すれば True．
    """
    return (choice != candidate) if vetoed else (choice == candidate)
