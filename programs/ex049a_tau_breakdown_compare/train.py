"""
ex049a：前のスライドの τ ごとの内訳と今の手法の比較（order_093）．学習は行わない．

1. 前：ex020 の E1_gt の grid_test.csv（Alpha-CLIP context1.5，vg_subtree，T = 1）から τ ごとの内訳と hP，hR，hF を読む．
2. 今：ex047 の τ ごとの箱の量（test）で，OWLv2 の全ての箱を正解の物体に対応付け（検出スコアの降順，IoU 0.5 以上），
   対応した細かい正解のある COCO の物体の判定（ex020 の instance_score）を数える．
3. 2つの内訳を表と図にする．

実験条件の履歴：
- order_093：TAUS = 0.01，0.02，0.05，0.1，0.2，0.3，test．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import OUTPUT_DIR, PROJECT_ROOT, ex047_records, load_module
from model import OLD_COLUMNS, PARTS, TAUS, breakdown

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_DATA, E20_TRAIN = load_module("ex020")[0], load_module("ex020")[2]
E40_DATA = load_module("ex040")[0]
box_iou, greedy_match = E17_TRAIN.box_iou, E17_TRAIN.greedy_match

SEED = 0
OLD_GRID = os.path.join(PROJECT_ROOT, "outputs", "ex020_coco_owl_alphaclip_granularity", "E1_gt",
                        "AlphaCLIP-ViT-B16_context1.5+vg_subtree", "grid_test.csv")


def old_table():
    """
    前のスライドの τ ごとの内訳（T = 1）．

    Returns:
        pd.DataFrame: "tau"，PARTS の名前，"hP"，"hR"，"hF"，"n"．
    """
    g = pd.read_csv(OLD_GRID)
    g = g[g.params.str.startswith("T=1,")].copy()
    g["tau"] = g.params.str.extract(r"tau=([0-9.]+)")[0].astype(float)
    g = g[g.tau.isin(TAUS)].sort_values("tau")
    return pd.DataFrame({"tau": g.tau, **{k: g[c] for k, c in OLD_COLUMNS.items()}, "hP": g.hP, "hR": g.hR, "hF": g.hF,
                         "n": g.n_fine_instances}).reset_index(drop=True)


def new_statuses(records, fine):
    """
    OWLv2 の全ての箱を正解の物体に対応付け，細かい正解のある COCO の物体の判定と計数を求める．

    Args:
        records (list[dict]): 1つの τ の箱の量（test）．
        fine (dict): 画像ID → [(正解のインデックス，クラス，細かい正解)]．

    Returns:
        tuple[list[str], np.ndarray, int]: 対応した物体の判定，計数の合計（|P∩G|，|P|，|G|），対応しなかった物体の数．
    """
    synsets = E20_DATA.class_synsets()
    statuses, counts, missed = [], np.zeros(3), 0
    for r in records:
        order = list(np.argsort(-r["det_scores"], kind="stable"))
        pairs = {g: p for p, g in greedy_match(box_iou(r["boxes"], r["gt_boxes"]), order).items()}
        for g, cls, fines in fine[r["image_id"]]:
            if not fines:
                continue
            if g not in pairs:
                missed += 1
                continue
            res = E20_TRAIN.instance_score(r["out_sub"][pairs[g]][0], fines, synsets[cls])
            statuses.append(res["status"])
            counts += [res["inter"], res["n_pred"], res["n_gt"]]
    return statuses, counts, missed


def new_table(fine):
    """
    今の手法の τ ごとの内訳．

    Args:
        fine (dict): test の fine_instances．

    Returns:
        pd.DataFrame: "tau"，PARTS の名前，"hP"，"hR"，"hF"，"n"，"missed"．
    """
    rows = []
    for tau in TAUS:
        statuses, counts, missed = new_statuses(ex047_records(tau, "test"), fine)
        h = E20_TRAIN.hierarchical_metrics(counts)
        rows.append({"tau": tau, **breakdown(statuses), "hP": h["hP"], "hR": h["hR"], "hF": h["hF"], "n": len(statuses), "missed": missed})
    return pd.DataFrame(rows)


def plot_breakdown(old, new, filename="fig_breakdown_compare.png"):
    """
    前と今の τ ごとの内訳の積み上げ棒（左：前，右：今）．

    Args:
        old (pd.DataFrame): old_table の戻り値．
        new (pd.DataFrame): new_table の戻り値．
        filename (str): 保存するファイル名．
    """
    colors = {"fine_correct": "#C00000", "coarse_correct": "#4C72B0", "wrong": "#A0A0A0", "none": "#E6E6E6"}
    labels = {"fine_correct": "fine & correct", "coarse_correct": "coarse but correct", "wrong": "wrong", "none": "no answer"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    titles = ("before (slides_2026C): GT boxes, context1.5, old vocab", "now: OWLv2 boxes matched to GT, rules vocab + corrections")
    for ax, d, title in zip(axes, (old, new), titles):
        x, bottom = np.arange(len(d)), np.zeros(len(d))
        for k in PARTS:
            ax.bar(x, d[k], bottom=bottom, color=colors[k], label=labels[k], width=0.7)
            if k == "fine_correct":
                for xi, v in zip(x, d[k]):
                    ax.text(xi, v / 2, f"{v:.2f}", ha="center", va="center", color="white", fontsize=9)
            bottom += d[k].to_numpy()
        ax.set_xticks(x, [f"{t:g}" for t in d.tau])
        ax.set_xlabel("τ")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("share of COCO objects with fine GT (test)")
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    前と今の τ ごとの内訳を求め，表と図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, _ = E40_DATA.load_instances(coco, splits)
    old, new = old_table(), new_table(fine["test"])
    old.to_csv(os.path.join(OUTPUT_DIR, "breakdown_before.csv"), index=False)
    new.to_csv(os.path.join(OUTPUT_DIR, "breakdown_now.csv"), index=False)
    plot_breakdown(old, new)
    print("前", old.round(3).to_string(), "今", new.round(3).to_string(), sep="\n", flush=True)


if __name__ == "__main__":
    train()
