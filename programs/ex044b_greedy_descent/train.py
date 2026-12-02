"""
ex044b：rules 語彙で，式4 を greedy（確率の最も大きい枝をたどる）に変えて評価する（order_086）．学習は行わない．

1. ex044a の rules のキャッシュ（語の文の特徴，VG の共起の表）を本実験にコピーし，ex043 の Context を rules 語彙で作る．
2. ex040a の image_quantities が使う ex030 の name_with_frame_rule を model の greedy_name に差し替えて，今の提案
   （共起の補正を80種類以外の名前の箱に限る，λ = 0.25）の箱ごとの量を作る．
3. θ を dev の open F で選んで評価し（ex043 の evaluate），今の式4（deepest．ex044a の rules）との差を test で画像単位の
   対応のあるブートストラップ（1000回）で検定する．
4. 名前の細かさ（出力の木の深さ）と，バナナの箱の名前の変化を数える．

実験条件の履歴：
- order_086：rules 語彙，τ = 0.05，枠の名前は答えなし，λ = 0.25，N_THETA = 15．
"""
import collections
import json
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import DATASET_DIR, OUTPUT_DIR, load_module
from model import greedy_name

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E29_MODEL = load_module("ex029")[1]
E40_DATA, E40_TRAIN = load_module("ex040")[0], load_module("ex040")[2]
E40A_TRAIN = load_module("ex040a")[2]
E43_TRAIN = load_module("ex043")[2]
E44A_DATA = load_module("ex044a")[0]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
LAMBDA = 0.25
RULES_DIR = os.path.join(E44A_DATA.DATASET_DIR, "rules")
CACHE_FILES = ["text_single.pt", "text_templates.pt", "text_templates_synonyms.pt", "vg_cooc.npz"]
EXPONENTS, DEDUP, MODE = E40_TRAIN.JUDGE[0], E40_TRAIN.JUDGE[1], E40_TRAIN.JUDGE[2]


def use_greedy():
    """
    ex043 の build_records が呼ぶ ex040a の image_quantities が使う ex030 の式4 を greedy に差し替える
    （各実験は他の実験のモジュールを別々に読み込むため，ex043 が読み込んだ ex040a のものを差し替える）．

    Returns:
        module: 差し替えた ex030 の model モジュール．
    """
    e30 = E43_TRAIN.E40A_TRAIN.E30_MODEL
    e30.name_with_frame_rule = lambda namer, mass, tau, rule: greedy_name(namer, mass, tau, rule, e30.generic_nodes(namer))
    return e30


def greedy_records(coco, splits, tree):
    """
    greedy の式4 で今の提案の箱ごとの量を作る（DATASET_DIR にキャッシュする）．

    Args:
        coco (dict): load_coco の戻り値．
        splits (dict): 分割．
        tree (dict): rules 語彙の木．

    Returns:
        dict[str, list[dict]]: 分割 → 箱の量．
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    for f in CACHE_FILES:
        if not os.path.exists(os.path.join(DATASET_DIR, f)):
            shutil.copy(os.path.join(RULES_DIR, f), DATASET_DIR)
    paths = {s: os.path.join(DATASET_DIR, f"records_greedy_{s}.pt") for s in SPLITS}
    if all(os.path.exists(p) for p in paths.values()):
        return {s: torch.load(p, weights_only=False) for s, p in paths.items()}
    E43_TRAIN.DATASET_DIR = DATASET_DIR
    e30 = use_greedy()
    assert e30.quantities.__globals__["name_with_frame_rule"] is e30.name_with_frame_rule  # 差し替えが効くことを確かめる
    ctx = E43_TRAIN.Context(coco, splits, tree)
    out = {s: E43_TRAIN.build_records(ctx, "greedy", LAMBDA, s) for s in SPLITS}
    del ctx
    torch.cuda.empty_cache()
    return out


def kept_names(records, theta):
    """
    θ の後に残した箱の細かい名前（Synset 名．答えなしは None）．

    Args:
        records (list[dict]): 箱の量．
        theta (dict): "theta_coco"，"theta_non"．

    Returns:
        list[str | None]: 残した箱ごとの名前．
    """
    out = []
    for r in records:
        s = E26_MODEL.effective_scores(r, E29_MODEL.judge_scores(r, EXPONENTS, DEDUP), theta["theta_coco"], theta["theta_non"], MODE)
        out += [r["out_sub"][k][0] for k in np.where(s >= 0)[0]]
    return out


def name_stats(names, tree):
    """
    名前の細かさとバナナの名前の数．

    Args:
        names (list[str | None]): kept_names の戻り値．
        tree (dict): 語の木．

    Returns:
        dict: "n"，"abstain_rate"，"mean_depth"（答えのある箱の木の深さの平均），"banana"（バナナに関する名前 → 数）．
    """
    named = [n for n in names if n]
    c = collections.Counter(n for n in named if "banana" in n)
    return {"n": len(names), "abstain_rate": 1 - len(named) / max(len(names), 1),
            "mean_depth": float(np.mean([tree["depth"][n] for n in named if n in tree["depth"]])), "banana": dict(c)}


def plot_summary(df, stats, filename="fig_summary.png"):
    """
    （a）test の指標，（b）残した箱の名前の木の深さの平均．

    Args:
        df (pd.DataFrame): 式4・分割ごとの指標．
        stats (dict): 式4 → name_stats（test）．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1]})
    t = df[df.split == "test"].set_index("name")
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F"), ("sub_hF", "hF"),
            ("noncoco_recall", "non-COCO covered"), ("noncoco_name_acc", "non-COCO name"))
    for j, n in enumerate(t.index):
        axes[0].bar(np.arange(len(cols)) + (j - 0.5) * 0.38, [t.loc[n, k] for k, _ in cols], 0.38, label=n)
    axes[0].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[0].set_title("(a) rules vocabulary, adopted method (test)")
    axes[0].legend(fontsize=8)
    axes[1].bar(list(stats), [s["mean_depth"] for s in stats.values()], color=["C0", "C1"])
    axes[1].set_title("(b) mean depth of kept names")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    rules 語彙で今の式4（deepest）と greedy を比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tree = json.load(open(os.path.join(RULES_DIR, "vg_tree.json")))
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    E43_TRAIN.OUTPUT_DIR = OUTPUT_DIR
    deepest = {s: torch.load(os.path.join(RULES_DIR, f"records_adopted_{s}.pt"), weights_only=False) for s in SPLITS}
    greedy = greedy_records(coco, splits, tree)
    os.makedirs(os.path.join(OUTPUT_DIR, "greedy"), exist_ok=True)
    results = {"deepest": E43_TRAIN.evaluate("deepest", deepest, fine, noncoco,
                                             os.path.join(E44A_DATA.OUTPUT_DIR, "rules", "theta_search_dev.csv")),
               "greedy": E43_TRAIN.evaluate("greedy", greedy, fine, noncoco, os.path.join(OUTPUT_DIR, "greedy", "theta_search_dev.csv"))}
    stats = {n: name_stats(kept_names(recs["test"], results[n]), tree) for n, recs in (("deepest", deepest), ("greedy", greedy))}
    save_json(stats, os.path.join(OUTPUT_DIR, "name_stats_test.json"))
    df = pd.DataFrame([{"name": n, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
                       for n, r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    ca, cb = results["deepest"]["counts"], results["greedy"]["counts"]
    sig = pd.DataFrame([{"metric": "coco_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco")},
                        {"metric": "coco80_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco")},
                        {"metric": "open_f1", **E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open")},
                        {"metric": "sub_hF", **E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"])}])
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    cols = ["name", "split", "kept_per_image", "coco_named_per_image", "f1", "coco80_precision", "coco80_f1", "open_f1", "sub_hF",
            "sub_naming_acc", "sub_finer_acc", "sub_rate_none", "noncoco_recall", "noncoco_name_acc"]
    print(df[[c for c in cols if c in df]].round(3).to_string(), flush=True)
    print(sig.round(3).to_string(), flush=True)
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    plot_summary(df, stats)


if __name__ == "__main__":
    train()
