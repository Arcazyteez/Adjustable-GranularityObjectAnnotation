"""
ex043：語の木の語義を直す（order_083）．学習は行わない．

語の木（ex020 の build_tree）の語は Visual Genome（VG）の注釈の Synset で，物の名前として誤った語義のものがある
（例：banana がバナナの木，mouse がネズミ，mug が「まぬけな人」）．各語の Synset を次の順の規則で直す．
1. coco：VG の語（または単数形）が COCO のクラス名と同じなら，そのクラスの Synset にする．
2. plant_food：Synset が植物（plant.n.02 の下位語）で，同じ語に食べられる果物・野菜（edible_fruit.n.01，vegetable.n.01 の
   下位語）の語義があれば，それにする．
3. lvis：VG の語（または単数形）が LVIS のカテゴリの名前か別名とちょうど1つ一致し，そのカテゴリの Synset の見出し語に
   その語があれば，その Synset にする．ただし VETO の語は，VG での使われ方と LVIS の語義が違うため直さない．
直した先が同じ Synset になる語はまとめる（語は VG の出現回数の多い方，COCO のクラスは COCO の名前）．
"""
import functools

from nltk.corpus import wordnet as wn

PLANT = ("plant.n.02",)
EDIBLE = ("edible_fruit.n.01", "vegetable.n.01")
# lvis の規則で直さない語（Claude が定義を見て，VG での主な使われ方と LVIS の語義が違うと判断したもの）
VETO = {
    "trunk": "VG では木の幹・象の鼻が主．LVIS は旅行かばん",
    "horn": "VG では動物の角・車の警笛．LVIS はコルネット（楽器）",
    "collar": "VG では襟・犬の首輪．LVIS はチョーカー",
    "pepper": "plant_food の規則でピーマンの語義にする",
    "cover": "覆いの意味が広く，蓋に限らない",
    "toy": "plaything（おもちゃ）の方が適切",
    "pad": "VG ではマウスパッド・膝当てなど多様",
    "mask": "顔を隠す仮面と防護の面のどちらもある",
    "heart": "VG ではハートの形が主．LVIS は心臓",
    "dresser": "chest_of_drawers（たんす）の方が適切",
    "bull": "bull.n.01（雄牛）の方が適切",
    "nut": "VG では食べる木の実とねじのナットの両方",
    "paddle": "卓球のラケットとカヌーのかいの両方",
    "needle": "VG では松葉と針の両方",
    "muzzle": "VG では動物の鼻づらが主",
    "spray": "VG では水しぶきが主",
    "pallet": "VG では荷物の台．LVIS は絵の具のパレット",
    "sash": "VG では窓枠が主",
    "flash": "VG では光のきらめきが主",
    "boiler": "ボイラーとやかんは違う物",
    "torch": "VG では炎のたいまつが主．LVIS は懐中電灯",
    "drumstick": "VG では鶏の脚と太鼓のばちの両方",
    "gong": "ゴングとチャイムは違う物",
    "reel": "VG では釣りのリールが主．LVIS はボビン",
    "bob": "意味が多様（髪型，浮き）",
}


def norm(name):
    """
    名前を比べるための正規化（小文字，"_" を空白に，括弧を除く）．

    Args:
        name (str): 名前．

    Returns:
        str: 正規化した名前．
    """
    return name.lower().replace("_", " ").replace("(", "").replace(")", "").strip()


def keys(word):
    """
    語とその単数形（末尾の s を除いたもの）．

    Args:
        word (str): VG の語．

    Returns:
        list[str]: 正規化した名前（重複なし）．
    """
    k = norm(word)
    return [k] + ([k[:-1]] if k.endswith("s") and len(k) > 3 else [])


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


def lemma_set(synset_name):
    """
    Synset の見出し語（小文字，"_" は空白）．

    Args:
        synset_name (str): Synset 名．

    Returns:
        set[str]: 見出し語の集合．
    """
    return {norm(l.name()) for l in wn.synset(synset_name).lemmas()}


def fixed_sense(word, synset, coco_names, lvis_names):
    """
    1つの語の直した Synset と規則．

    Args:
        word (str): VG の語．
        synset (str): 今の Synset 名．
        coco_names (dict[str, str]): 正規化した COCO のクラス名 → Synset 名．
        lvis_names (dict[str, set[str]]): 正規化した LVIS のカテゴリの名前と別名 → Synset 名の集合．

    Returns:
        tuple[str, str | None]: 直した Synset 名（直さなければ今のもの），規則（"coco"，"plant_food"，"lvis"，None）．
    """
    ks = keys(word)
    for k in ks:
        if k in coco_names and coco_names[k] != synset:
            return coco_names[k], "coco"
    if ancestors(synset) & set(PLANT):
        for k in ks:
            for a in wn.synsets(k.replace(" ", "_"), "n"):
                if a.name() != synset and ancestors(a.name()) & set(EDIBLE):
                    return a.name(), "plant_food"
    if norm(word) in VETO:
        return synset, None
    for k in ks:
        cand = lvis_names.get(k, set())
        if len(cand) != 1 or synset in cand:
            continue
        target = next(iter(cand))
        try:
            if k in lemma_set(target):
                return target, "lvis"
        except Exception:   # 現在の WordNet に無い Synset
            continue
    return synset, None


def remap_words(words, counts, coco_classes, lvis_names):
    """
    語彙の全ての語の Synset を直し，同じ Synset になった語をまとめる．

    Args:
        words (dict[str, str]): Synset 名 → 語（VG の語彙と COCO のクラス）．
        counts (dict[str, int]): Synset 名 → VG の出現回数．
        coco_classes (dict[str, str]): COCO のクラス名 → Synset 名．
        lvis_names (dict[str, set[str]]): 正規化した LVIS の名前 → Synset 名の集合．

    Returns:
        tuple[dict[str, str], dict[str, int], list[dict]]: 直した語彙（Synset 名 → 語），直した出現回数，直した語の一覧．
    """
    coco_syn = set(coco_classes.values())
    coco_names = {norm(c): s for c, s in coco_classes.items()}
    out, cnt, changes = {}, {}, []
    best = {}
    for s, w in words.items():
        t, rule = (s, None) if s in coco_syn else fixed_sense(w, s, coco_names, lvis_names)
        if rule:
            changes.append({"word": w, "old": s, "new": t, "rule": rule, "vg_count": counts.get(s, 0)})
        cnt[t] = cnt.get(t, 0) + counts.get(s, 0)
        if t in coco_syn:
            out[t] = next(c for c, x in coco_classes.items() if x == t)
        elif counts.get(s, 0) > best.get(t, -1):
            out[t], best[t] = w, counts.get(s, 0)
    return out, cnt, changes
