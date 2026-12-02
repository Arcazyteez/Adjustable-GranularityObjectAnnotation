"""
ex049：既定の τ を 0.1 にした今の提案の最終の評価（order_092）．学習は行わない．

1. ex047 の τ ごとの箱の量のキャッシュ（τ = 0.05，0.1）を読む．
2. ex046 の evaluate（全ての部品）で θ を dev の open F で選び，dev と test の指標を求める（θ の探索結果は OUTPUT_DIR/tau_{τ}/ に置く）．
   θ が ex047 で選んだ値と同じことを確かめる．
3. test で τ = 0.1 と 0.05 の差を，画像単位の対応のあるブートストラップ（1000回）で検定する．
4. 発表用の図（流れの図，2つの τ の比較）を作る．

実験条件の履歴：
- order_092：OLD_TAU = 0.05，NEW_TAU = 0.1，rules 語彙，全ての部品．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from data import OUTPUT_DIR, ex047_records, ex047_thetas, load_module
from model import NEW_TAU, OLD_TAU, PIPELINE, diff_rows

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_TRAIN = load_module("ex026")[2]
E40_DATA = load_module("ex040")[0]
E46_MODEL, E46_TRAIN = load_module("ex046")[1], load_module("ex046")[2]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ("dev", "test")
FULL = {c: True for c in E46_MODEL.COMPONENTS}


def evaluate_tau(tau, fine, noncoco):
    """
    1つの τ の dev と test の指標と test の計数．

    Args:
        tau (float): τ．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．

    Returns:
        dict: ex046 の evaluate の戻り値．
    """
    E46_TRAIN.OUTPUT_DIR = os.path.join(OUTPUT_DIR, f"tau_{tau:g}")
    records = {s: ex047_records(tau, s) for s in SPLITS}
    res = E46_TRAIN.evaluate(FULL, records, fine, noncoco, SPLITS)
    ref = ex047_thetas()[tau]
    assert abs(res["theta_coco"] - ref[0]) < 1e-9 and (res["theta_non"] == ref[1] or abs(res["theta_non"] - ref[1]) < 1e-9), (res, ref)
    return res


def significance(a, b):
    """
    test の差（b − a）の検定（画像単位の対応のあるブートストラップ）．

    Args:
        a (dict): τ = OLD_TAU の evaluate の戻り値．
        b (dict): τ = NEW_TAU の evaluate の戻り値．

    Returns:
        list[dict]: 指標ごとの差と p 値．
    """
    ca, cb = a["counts"], b["counts"]
    return [{"metric": "coco_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco")},
            {"metric": "coco80_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco")},
            {"metric": "open_f1", **E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open")},
            {"metric": "sub_hF", **E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"])}]


def plot_compare(df, sig, filename="fig_tau_compare.png"):
    """
    test の τ = 0.05 と 0.1 の指標の比較（検定した指標には p 値を付ける）．

    Args:
        df (pd.DataFrame): diff_rows の表．
        sig (pd.DataFrame): significance の表．
        filename (str): 保存するファイル名．
    """
    names = {"f1": "COCO F", "coco80_f1": "COCO F80", "open_f1": "open F", "sub_hF": "hF", "sub_naming_acc": "COCO fine\nnaming acc",
             "noncoco_recall": "non-COCO\ncovered", "noncoco_name_acc": "non-COCO\nname correct"}
    p = dict(zip(sig.metric.replace({"coco_f1": "f1"}), sig.p_value))
    d = df[(df.split == "test") & df.metric.isin(names)].set_index("metric").loc[list(names)]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, d.old, 0.4, color="C7", label=f"τ = {OLD_TAU:g} (before)")
    ax.bar(x + 0.2, d.new, 0.4, color="C0", label=f"τ = {NEW_TAU:g} (now)")
    for xi, (m, a, b) in enumerate(zip(d.index, d.old, d.new)):
        ax.text(xi - 0.2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(xi + 0.2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=7)
        if m in p:
            ax.text(xi, max(a, b) + 0.05, f"p = {p[m]:.3f}", ha="center", fontsize=7, color="C3")
    ax.set_xticks(x, [names[m] for m in d.index], fontsize=8)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("value (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def plot_pipeline(filename="fig_pipeline.png"):
    """
    今の提案の流れの図（model の PIPELINE の段を左から右へ並べる）．

    Args:
        filename (str): 保存するファイル名．
    """
    fig, ax = plt.subplots(figsize=(13, 2.6))
    w, gap = 1.0, 0.35
    for k, (title, body, color) in enumerate(PIPELINE):
        x = k * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1, boxstyle="round,pad=0.03", fc=color, ec="k", lw=0.8))
        ax.text(x + w / 2, 0.8, title, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x + w / 2, 0.38, body, ha="center", va="center", fontsize=7)
        if k < len(PIPELINE) - 1:
            ax.annotate("", (x + w + gap - 0.03, 0.5), (x + w + 0.03, 0.5), arrowprops={"arrowstyle": "->", "lw": 1.2})
    ax.set_xlim(-0.1, len(PIPELINE) * (w + gap) - gap + 0.1)
    ax.set_ylim(-0.1, 1.1)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    τ = 0.05 と 0.1 を評価し，指標の表と検定の結果を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    res = {t: evaluate_tau(t, fine, noncoco) for t in (OLD_TAU, NEW_TAU)}
    rows = [r for s in SPLITS for r in diff_rows(res[OLD_TAU][s], res[NEW_TAU][s], s)]
    df, sig = pd.DataFrame(rows), pd.DataFrame(significance(res[OLD_TAU], res[NEW_TAU]))
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    save_json({"old_tau": OLD_TAU, "new_tau": NEW_TAU, **{f"theta_tau{t:g}": [res[t]["theta_coco"], res[t]["theta_non"]] for t in res}},
              os.path.join(OUTPUT_DIR, "config.json"))
    plot_compare(df, sig)
    plot_pipeline()
    print(df.round(4).to_string(), flush=True)
    print(sig.round(4).to_string(), flush=True)


if __name__ == "__main__":
    train()
