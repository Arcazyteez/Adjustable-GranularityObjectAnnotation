"""
ex044：語の木の語彙を手作業なしで直す（order_084）．学習は行わない．

- A（意味の選び方）：VG の各語について，WordNet の名詞の意味を全て候補にし，名前付けと同じ Alpha-CLIP の文の特徴で
  「a photo of a {語}.」に最も近い「a photo of a {語}, {意味の説明}.」の意味を選ぶ（sense_prompts，choose_senses）．
- B（語彙の絞り方）：名前の候補は箱で囲める物に限る．物理的な存在（PHYSICAL）の下位語でない意味と，場所・部屋・区域
  （NOT_BOXABLE）の下位語の意味を候補から外す（boxable）．候補が残らない語は語彙から除く．COCO の80クラスは必ず残す．
- A の変種（order_084 の実行中に追加）：計画どおりの A は，語が別名にすぎない意味（kiwi → ニュージーランド人など）を
  多く選んだため，その語が最初の見出し語（主な名前）である意味だけを候補にする版（main_only）も作る．
- 同じ意味になった語はまとめる（COCO のクラスは COCO の名前，それ以外は VG の出現回数の多い語）．
"""
import functools

import numpy as np
from nltk.corpus import wordnet as wn

PHYSICAL = "physical_entity.n.01"
NOT_BOXABLE = ("location.n.01", "room.n.01", "area.n.05")


@functools.lru_cache(maxsize=None)
def ancestors(synset_name):
    """
    Synset の全ての上位語（自身を含む）．

    Args:
        synset_name (str): Synset 名．

    Returns:
        frozenset[str]: Synset 名の集合．
    """
    return frozenset(a.name() for p in wn.synset(synset_name).hypernym_paths() for a in p)


def boxable(synset_name):
    """
    箱で囲める物の意味か（物理的な存在の下位語で，場所・部屋・区域の下位語でない）．

    Args:
        synset_name (str): Synset 名．

    Returns:
        bool: 囲める物なら True．
    """
    a = ancestors(synset_name)
    return PHYSICAL in a and not (a & set(NOT_BOXABLE))


def candidate_senses(word, synset, main_only=False):
    """
    語の意味の候補（WordNet の名詞の意味．元の VG の意味も含める）．

    Args:
        word (str): VG の語．
        synset (str): VG の意味．
        main_only (bool): その語（または単数形）が最初の見出し語（主な名前）である意味だけにするか（元の意味は常に含める）．

    Returns:
        list[str]: Synset 名（元の意味が先頭）．
    """
    lemma = word.strip().lower().replace(" ", "_")
    forms = list(dict.fromkeys([lemma, wn.morphy(lemma, wn.NOUN) or lemma]))
    names = [synset]
    for form in forms:
        for s in wn.synsets(form, "n"):
            if s.name() in names or (main_only and s.lemmas()[0].name().lower() not in forms):
                continue
            names.append(s.name())
    return names


def sense_prompts(word, senses):
    """
    語と意味の候補の文．

    Args:
        word (str): 語．
        senses (list[str]): Synset 名．

    Returns:
        tuple[str, list[str]]: 語だけの文，意味ごとの文．
    """
    return f"a photo of a {word}.", [f"a photo of a {word}, {wn.synset(s).definition()}." for s in senses]


def choose_senses(word_feat, sense_feats, senses, use_boxable):
    """
    語の文に最も近い意味の文の意味を選ぶ．

    Args:
        word_feat (np.ndarray): 語だけの文の特徴（D，正規化済み）．
        sense_feats (np.ndarray): 意味ごとの文の特徴（S×D，正規化済み）．
        senses (list[str]): Synset 名（S）．
        use_boxable (bool): B（箱で囲める物に限る）を使うか．

    Returns:
        str | None: 選んだ Synset 名（B で候補が残らなければ None）．
    """
    ok = np.array([boxable(s) if use_boxable else True for s in senses], bool)
    if not ok.any():
        return None
    sim = np.where(ok, np.asarray(sense_feats) @ np.asarray(word_feat), -np.inf)
    return senses[int(np.argmax(sim))]


def merge_words(choice, words, counts, coco_classes):
    """
    選んだ意味で語彙を作り直し，同じ意味になった語をまとめる．

    Args:
        choice (dict[str, str | None]): 元の Synset 名 → 選んだ Synset 名（None は語彙から除く）．
        words (dict[str, str]): 元の Synset 名 → 語．
        counts (dict[str, int]): 元の Synset 名 → VG の出現回数．
        coco_classes (dict[str, str]): COCO のクラス名 → Synset 名．

    Returns:
        tuple[dict[str, str], dict[str, int]]: 新しい語彙（Synset 名 → 語），出現回数．
    """
    coco_name = {s: c for c, s in coco_classes.items()}
    out, cnt, best = {}, {}, {}
    for s, w in words.items():
        t = s if s in coco_name else choice.get(s, s)
        if t is None:
            continue
        cnt[t] = cnt.get(t, 0) + counts.get(s, 0)
        if t in coco_name:
            out[t] = coco_name[t]
        elif counts.get(s, 0) > best.get(t, -1):
            out[t], best[t] = w, counts.get(s, 0)
    return out, cnt
