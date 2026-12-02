"""
ex044：語の木の語彙を手作業なしで直し，今の提案で評価する（order_084）．学習は行わない．

1. select_senses：VG の各語の意味の候補を，名前付けと同じ Alpha-CLIP の文の特徴で選ぶ（A）．B（箱で囲める物に限る）の
   ありとなしの両方を求め，語ごとの選んだ意味を sense_choice.csv に保存する．
2. agreement：ex043 で Claude が定義を見て判断した192語と，A が選んだ意味の一致率を求める．
3. 語彙ごと（AUTO．全体の流れで評価するのは EVALUATE の A＋B の2つ）に木を作り，ex043 の Context と build_records で今の提案
   （共起の補正を80種類以外の名前の箱に限る，λ = 0.25）の箱ごとの量を作り，θ を dev の open F で選んで評価する．
4. original（ex040a）と manual（ex043）も同じ evaluate で評価し，original との差と manual との差を test で
   画像単位の対応のあるブートストラップ（1000回）で検定する．

実験条件の履歴：
- order_084：意味の文は「a photo of a {語}, {意味の説明}.」，候補は全ての意味（auto_sense*）と主な名前の意味だけ（auto_main*，
  実行中に追加），B は physical_entity の下位語で location・room・area の
  下位語でないもの，λ = 0.25，N_THETA = 15．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, build_tree_from, load_module
from model import boxable, candidate_senses, choose_senses, merge_words, sense_prompts

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA, E19_TRAIN = load_module("ex019")[0], load_module("ex019")[2]
E20_DATA, E20_TRAIN = load_module("ex020")[0], load_module("ex020")[2]
E26_TRAIN = load_module("ex026")[2]
E30_TRAIN = load_module("ex030")[2]
E40_DATA = load_module("ex040")[0]
E40D_MODEL = load_module("ex040d")[1]
E43_DATA, E43_MODEL, E43_TRAIN = load_module("ex043")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
LAMBDA = 0.25
# 語彙 → (主な名前の意味だけにするか，B を使うか)．auto_main* は計画の後に追加した変種（model の説明を参照）
AUTO = {"auto_sense": (False, False), "auto_sense_object": (False, True), "auto_main": (True, False), "auto_main_object": (True, True)}
EVALUATE = ["auto_sense_object", "auto_main_object"]          # 全体の流れで評価する語彙
COMPARE = [("original", "auto_sense_object"), ("original", "auto_main_object"), ("manual", "auto_main_object"), ("original", "manual")]


def base_vocab():
    """
    元の語彙（VG の語と COCO の80クラス）と VG の出現回数．

    Returns:
        tuple[dict[str, str], dict[str, int]]: Synset 名 → 語，Synset 名 → 回数．
    """
    words = E20_DATA.vg_vocab()
    words.update({s: c for c, s in E20_DATA.class_synsets().items()})
    return words, E20_DATA.vg_counts()["counts"]


def select_senses(words):
    """
    VG の各語の意味を Alpha-CLIP の文の特徴で選ぶ（B のありとなし．DATASET_DIR にキャッシュする）．

    Args:
        words (dict[str, str]): Synset 名 → 語．

    Returns:
        pd.DataFrame: 語ごとの "synset"（元の意味），"word"，AUTO の語彙ごとの選んだ意味（None は除く）．
    """
    path = os.path.join(DATASET_DIR, "sense_choice.csv")
    if os.path.exists(path):
        return pd.read_csv(path, keep_default_na=False).replace({"": None})
    coco = set(E20_DATA.class_synsets().values())
    pool = E19_TRAIN.EmbedderPool()
    emb = pool.get(E30_TRAIN.EMB)
    rows = []
    for s, w in tqdm(words.items(), desc="意味の選択", leave=False):
        if s in coco:
            continue
        row = {"synset": s, "word": w}
        for name, (main_only, use_b) in AUTO.items():
            senses = candidate_senses(w, s, main_only)
            word_text, sense_texts = sense_prompts(w, senses)
            f = emb.text_features([word_text] + sense_texts).numpy()
            row[name] = choose_senses(f[0], f[1:], senses, use_b)
        rows.append(row)
    del pool
    torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    os.makedirs(DATASET_DIR, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def agreement(choice):
    """
    ex043 で Claude が判断した192語と，B を使わない A（auto_sense，auto_main）の一致率．直した語は直した先の意味と同じなら，
    除外した語は LVIS の意味を選ばなければ一致とする．

    Args:
        choice (pd.DataFrame): select_senses の戻り値．

    Returns:
        tuple[pd.DataFrame, dict]: 語ごとの判断と一致，A の変種 → 規則ごとの一致率．
    """
    words, counts = base_vocab()
    coco = E20_DATA.class_synsets()
    coco_names = {E43_MODEL.norm(c): s for c, s in coco.items()}
    lvis = E43_DATA.lvis_names()
    veto, E43_MODEL.VETO = E43_MODEL.VETO, {}
    rows = []
    autos = {n: dict(zip(choice.synset, choice[n])) for n in ("auto_sense", "auto_main")}
    for s, w in words.items():
        if s in coco.values():
            continue
        t, rule = E43_MODEL.fixed_sense(w, s, coco_names, lvis)
        if rule is None:
            continue
        vetoed = E43_MODEL.norm(w) in veto and rule == "lvis"
        row = {"word": w, "old": s, "candidate": t, "rule": rule, "manual": s if vetoed else t, "vetoed": vetoed}
        for n, auto in autos.items():
            a = auto.get(s)
            row |= {n: a, f"agree_{n}": (a != t) if vetoed else (a == t)}
        rows.append(row)
    E43_MODEL.VETO = veto
    df = pd.DataFrame(rows)
    summary = {}
    for n in autos:
        c = f"agree_{n}"
        summary[n] = {"all": float(df[c].mean()), "n": len(df), **{r: float(d[c].mean()) for r, d in df.groupby("rule")},
                      "vetoed": float(df[df.vetoed][c].mean()), "n_vetoed": int(df.vetoed.sum())}
    return df, summary


def build_auto_tree(name, choice):
    """
    自動で直した語彙の木．

    Args:
        name (str): AUTO のいずれか．
        choice (pd.DataFrame): select_senses の戻り値．

    Returns:
        tuple[dict, dict]: 木，語彙の統計（語の数，意味を変えた語，除いた語）．
    """
    words, counts = base_vocab()
    c = {s: (None if t is None else t) for s, t in zip(choice.synset, choice[name])}
    new_words, new_counts = merge_words(c, words, counts, E20_DATA.class_synsets())
    tree = build_tree_from(new_words, new_counts, os.path.join(DATASET_DIR, name, "vg_tree.json"))
    stats = {"n_words": len(new_words), "n_changed": int(sum(t is not None and t != s for s, t in c.items())),
             "n_removed": int(sum(t is None for t in c.values()))}
    return tree, stats


def run_vocab(name, tree, coco, splits, fine, noncoco):
    """
    1つの語彙で今の提案の箱ごとの量を作り，評価する（ex043 の Context，build_records，evaluate）．

    Args:
        name (str): 語彙の名前．
        tree (dict): 語の木．
        coco (dict): load_coco の戻り値．
        splits (dict): 分割．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．

    Returns:
        dict: ex043 の evaluate の戻り値．
    """
    d = os.path.join(DATASET_DIR, name)
    os.makedirs(d, exist_ok=True)
    E43_TRAIN.DATASET_DIR, E43_TRAIN.OUTPUT_DIR = d, OUTPUT_DIR
    recs = {s: os.path.join(d, f"records_adopted_{s}.pt") for s in SPLITS}
    if all(os.path.exists(p) for p in recs.values()):
        records = {s: torch.load(p, weights_only=False) for s, p in recs.items()}
    else:
        ctx = E43_TRAIN.Context(coco, splits, tree)
        records = {s: E43_TRAIN.build_records(ctx, "adopted", LAMBDA, s) for s in SPLITS}
        del ctx
        torch.cuda.empty_cache()
    os.makedirs(os.path.join(OUTPUT_DIR, name), exist_ok=True)
    return E43_TRAIN.evaluate(name, records, fine, noncoco, os.path.join(OUTPUT_DIR, name, "theta_search_dev.csv"))


def significance(results):
    """
    語彙の組ごとの差の検定（test，画像単位の対応のあるブートストラップ）．

    Args:
        results (dict[str, dict]): 語彙 → evaluate の戻り値．

    Returns:
        pd.DataFrame: 組ごとの COCO の F値，COCO F80，open F，hF の差と p 値．
    """
    rows = []
    for a, b in COMPARE:
        ca, cb = results[a]["counts"], results[b]["counts"]
        row = {"a": a, "b": b}
        row |= {f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco").items()}
        row |= {f"coco80_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco").items()}
        row |= {f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open").items()}
        row |= {f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"]).items()}
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(df, agree, filename="fig_summary.png"):
    """
    （a）A の変種と Claude の判断の一致率（規則ごと），（b）語彙ごとの test の指標．

    Args:
        df (pd.DataFrame): 語彙・分割ごとの指標．
        agree (dict): agreement の一致率（A の変種 → 規則 → 一致率）．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 3]})
    keys = [k for k in ("coco", "plant_food", "lvis", "vetoed", "all") if k in agree["auto_sense"]]
    for j, n in enumerate(("auto_sense", "auto_main")):
        axes[0].bar(np.arange(len(keys)) + (j - 0.5) * 0.38, [agree[n][k] for k in keys], 0.38, label=n)
    axes[0].set_xticks(np.arange(len(keys)), keys)
    axes[0].legend(fontsize=8)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("(a) agreement of A with manual check")
    t = df[df.split == "test"].set_index("name")
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F"), ("sub_hF", "hF"),
            ("noncoco_recall", "non-COCO covered"), ("noncoco_name_acc", "non-COCO name"))
    order = ["original", "manual", *EVALUATE]
    w = 0.8 / len(order)
    for j, n in enumerate(order):
        axes[1].bar(np.arange(len(cols)) + (j - (len(order) - 1) / 2) * w, [t.loc[n, k] for k, _ in cols], w, label=n)
    axes[1].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[1].set_title("(b) vocabulary (adopted method, test)")
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    手作業なしの語彙を作り，今の提案で original，manual と比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    words, _ = base_vocab()
    choice = select_senses(words)
    choice.to_csv(os.path.join(OUTPUT_DIR, "sense_choice.csv"), index=False)
    agree_df, agree = agreement(choice)
    agree_df.to_csv(os.path.join(OUTPUT_DIR, "agreement_with_manual.csv"), index=False)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    E43_TRAIN.OUTPUT_DIR = OUTPUT_DIR
    results = {"original": E43_TRAIN.evaluate("original", {s: E43_TRAIN.old_records(E40D_MODEL.ADOPTED, s) for s in SPLITS}, fine, noncoco,
                                              os.path.join(load_module("ex040a")[0].OUTPUT_DIR, E40D_MODEL.ADOPTED, "theta_search_dev.csv")),
               "manual": E43_TRAIN.evaluate("manual", {s: torch.load(os.path.join(E43_DATA.DATASET_DIR, f"records_fixed_adopted_{s}.pt"),
                                                                     weights_only=False) for s in SPLITS}, fine, noncoco,
                                            os.path.join(E43_DATA.OUTPUT_DIR, "fixed_adopted", "theta_search_dev.csv"))}
    stats = {"original": {"n_words": sum(w is not None for w in E20_DATA.build_tree()["words"].values())},
             "manual": {"n_words": sum(w is not None for w in E43_DATA.build_fixed_tree()[0]["words"].values())}}
    for name in AUTO:
        tree, stats[name] = build_auto_tree(name, choice)
        if name in EVALUATE:
            results[name] = run_vocab(name, tree, coco, splits, fine, noncoco)
    save_json({"agreement": agree, "vocab": stats}, os.path.join(OUTPUT_DIR, "vocab_stats.json"))
    df = pd.DataFrame([{"name": n, "split": s, **stats.get(n, {}), "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
                       for n, r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    sig = significance(results)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    print("一致率:", {n: {k: round(v, 3) for k, v in a.items()} for n, a in agree.items()}, flush=True)
    print("語彙:", stats, flush=True)
    cols = ["name", "split", "kept_per_image", "coco_named_per_image", "f1", "coco80_precision", "coco80_f1", "open_f1", "sub_hF",
            "sub_naming_acc", "noncoco_recall", "noncoco_name_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["a", "b", "coco_f1_diff", "coco_f1_p_value", "coco80_f1_diff", "coco80_f1_p_value", "open_f1_diff", "open_f1_p_value",
               "sub_hF_diff", "sub_hF_p_value"]].round(3).to_string(), flush=True)
    plot_summary(df, agree)


if __name__ == "__main__":
    train()
