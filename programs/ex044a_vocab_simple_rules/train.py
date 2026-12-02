"""
ex044a：簡単な規則だけの語彙と，短い文での意味の選択（order_085）．学習は行わない．

1. rules 語彙：ex043 の coco と plant_food の規則だけで語の意味を直し（remap_words に LVIS の名前を渡さない），
   ex044 の build_tree_from で木を作る．ex043 の Context・build_records で今の提案（λ = 0.25）の箱ごとの量を作り，
   θ を dev の open F で選んで評価する．original（ex040a）と manual（ex043）との差を test で画像単位の対応のある
   ブートストラップ（1000回）で検定する．
2. 短い文での意味の選択：ex043 で Claude が判断した208語について，上位語を使った短い文（model の SENSE_TEMPLATES）で
   意味を選び，一致率を求める（候補は全ての意味と主な名前の意味だけの2通り）．一致率が GATE 以上の場合だけ，
   全ての語の意味を選び直して全体の流れで評価する．

実験条件の履歴：
- order_085：WORD_TEMPLATES・SENSE_TEMPLATES は model の通り，GATE = 0.85，λ = 0.25，N_THETA = 15．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, load_module
from model import agrees, mean_feature, short_prompts

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA, E19_TRAIN = load_module("ex019")[0], load_module("ex019")[2]
E20_DATA, E20_TRAIN = load_module("ex020")[0], load_module("ex020")[2]
E26_TRAIN = load_module("ex026")[2]
E30_TRAIN = load_module("ex030")[2]
E40_DATA = load_module("ex040")[0]
E40A_DATA = load_module("ex040a")[0]
E40D_MODEL = load_module("ex040d")[1]
E43_DATA, E43_TRAIN = load_module("ex043")[0], load_module("ex043")[2]
E44_DATA, E44_MODEL, E44_TRAIN = load_module("ex044")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
LAMBDA = 0.25
GATE = 0.85
SHORT = {"short_all": False, "short_main": True}      # 短い文での意味の選択 → 主な名前の意味だけにするか
COMPARE = [("original", "rules"), ("manual", "rules"), ("original", "manual")]


def rules_vocab():
    """
    coco と plant_food の規則だけで直した語彙．

    Returns:
        tuple[dict[str, str], dict[str, int], pd.DataFrame]: Synset 名 → 語，出現回数，直した語の一覧．
    """
    words, counts = E44_TRAIN.base_vocab()
    new_words, new_counts, changes = E43_DATA.own_model().remap_words(words, counts, E20_DATA.class_synsets(), {})
    return new_words, new_counts, pd.DataFrame(changes).sort_values("vg_count", ascending=False)


def short_choice(emb, word, synset, main_only):
    """
    短い文で1つの語の意味を選ぶ．

    Args:
        emb: Alpha-CLIP の埋め込み（text_features を持つ）．
        word (str): 語．
        synset (str): 元の意味．
        main_only (bool): 主な名前の意味だけを候補にするか．

    Returns:
        str: 選んだ Synset 名．
    """
    senses = E44_MODEL.candidate_senses(word, synset, main_only)
    word_texts, sense_texts = short_prompts(word, senses)
    w = mean_feature(emb.text_features(word_texts).numpy())
    s = np.stack([mean_feature(emb.text_features(t).numpy()) for t in sense_texts])
    return senses[int(np.argmax(s @ w))]


def short_agreement():
    """
    Claude が判断した208語について，短い文で選んだ意味の一致率を求める．

    Returns:
        tuple[pd.DataFrame, dict]: 語ごとの選んだ意味と一致，変種 → 規則ごとの一致率．
    """
    manual = pd.read_csv(os.path.join(E44_DATA.OUTPUT_DIR, "agreement_with_manual.csv"))
    pool = E19_TRAIN.EmbedderPool()
    emb = pool.get(E30_TRAIN.EMB)
    for name, main_only in SHORT.items():
        manual[name] = [short_choice(emb, w, s, main_only) for w, s in tqdm(zip(manual.word, manual.old), total=len(manual), desc=name,
                                                                          leave=False)]
        manual[f"agree_{name}"] = [agrees(c, t, v) for c, t, v in zip(manual[name], manual.candidate, manual.vetoed)]
    del pool
    torch.cuda.empty_cache()
    summary = {}
    for name in [*SHORT, "auto_sense", "auto_main"]:
        c = f"agree_{name}"
        summary[name] = {"all": float(manual[c].mean()), **{r: float(d[c].mean()) for r, d in manual.groupby("rule")},
                         "vetoed": float(manual[manual.vetoed][c].mean())}
    return manual, summary


def run_vocab(name, tree, coco, splits, fine, noncoco):
    """
    1つの語彙で今の提案の箱ごとの量を作り，評価する（ex044 の run_vocab と同じ．保存先は本実験）．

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
    paths = {s: os.path.join(d, f"records_adopted_{s}.pt") for s in SPLITS}
    if all(os.path.exists(p) for p in paths.values()):
        records = {s: torch.load(p, weights_only=False) for s, p in paths.items()}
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
    for a, b in COMPARE + [("original", n) for n in results if n in SHORT]:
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
    （a）意味の選び方ごとの Claude の判断との一致率，（b）語彙ごとの test の指標．

    Args:
        df (pd.DataFrame): 語彙・分割ごとの指標．
        agree (dict): short_agreement の一致率．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.2, 3]})
    names = ["auto_sense", "auto_main", *SHORT]
    axes[0].bar(names, [agree[n]["all"] for n in names], color=["#999999", "#999999", "C0", "C0"])
    axes[0].axhline(GATE, color="red", ls=":", lw=1)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("(a) agreement with manual check (208 words)")
    axes[0].tick_params(axis="x", labelsize=8)
    t = df[df.split == "test"].set_index("name")
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F"), ("sub_hF", "hF"),
            ("noncoco_recall", "non-COCO covered"), ("noncoco_name_acc", "non-COCO name"))
    order = list(t.index)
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
    短い文での意味の選択の一致率を求め，rules 語彙（と一致率が GATE 以上の短い文の語彙）を今の提案で評価する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    agree_df, agree = short_agreement()
    agree_df.to_csv(os.path.join(OUTPUT_DIR, "short_agreement.csv"), index=False)
    print("一致率:", {n: {k: round(v, 3) for k, v in a.items()} for n, a in agree.items()}, flush=True)
    words, counts, changes = rules_vocab()
    changes.to_csv(os.path.join(OUTPUT_DIR, "rules_changes.csv"), index=False)
    trees = {"rules": E44_DATA.build_tree_from(words, counts, os.path.join(DATASET_DIR, "rules", "vg_tree.json"))}
    for name in SHORT:
        if agree[name]["all"] < GATE:
            continue
        base, base_counts = E44_TRAIN.base_vocab()
        pool = E19_TRAIN.EmbedderPool()
        emb = pool.get(E30_TRAIN.EMB)
        coco = set(E20_DATA.class_synsets().values())
        choice = {s: short_choice(emb, w, s, SHORT[name]) for s, w in tqdm(base.items(), desc=name, leave=False) if s not in coco}
        del pool
        w2, c2 = E44_MODEL.merge_words(choice, base, base_counts, E20_DATA.class_synsets())
        trees[name] = E44_DATA.build_tree_from(w2, c2, os.path.join(DATASET_DIR, name, "vg_tree.json"))
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    E43_TRAIN.OUTPUT_DIR = OUTPUT_DIR
    results = {"original": E43_TRAIN.evaluate("original", {s: E43_TRAIN.old_records(E40D_MODEL.ADOPTED, s) for s in SPLITS}, fine, noncoco,
                                              os.path.join(E40A_DATA.OUTPUT_DIR, E40D_MODEL.ADOPTED, "theta_search_dev.csv")),
               "manual": E43_TRAIN.evaluate("manual", {s: torch.load(os.path.join(E43_DATA.DATASET_DIR, f"records_fixed_adopted_{s}.pt"),
                                                                     weights_only=False) for s in SPLITS}, fine, noncoco,
                                            os.path.join(E43_DATA.OUTPUT_DIR, "fixed_adopted", "theta_search_dev.csv"))}
    for name, tree in trees.items():
        results[name] = run_vocab(name, tree, coco, splits, fine, noncoco)
    stats = {"rules": {"n_words": len(words), "n_changes": len(changes), "rules": changes.rule.value_counts().to_dict()}, "agreement": agree}
    save_json(stats, os.path.join(OUTPUT_DIR, "vocab_stats.json"))
    df = pd.DataFrame([{"name": n, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
                       for n, r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    sig = significance(results)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    print("rules:", stats["rules"], flush=True)
    cols = ["name", "split", "kept_per_image", "coco_named_per_image", "f1", "coco80_precision", "coco80_f1", "open_f1", "sub_hF",
            "sub_naming_acc", "noncoco_recall", "noncoco_name_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["a", "b", "coco_f1_diff", "coco_f1_p_value", "coco80_f1_diff", "coco80_f1_p_value", "open_f1_diff", "open_f1_p_value",
               "sub_hF_diff", "sub_hF_p_value"]].round(3).to_string(), flush=True)
    plot_summary(df, agree)


if __name__ == "__main__":
    train()
