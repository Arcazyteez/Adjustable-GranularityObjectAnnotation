"""
ex047：τ による名前の細かさの変化（主張2の図，order_090）．学習は行わない．

1. ex046 の DATASET_DIR のキャッシュ（rules 語彙の語の文の特徴など）で ex043 の Context を作る．
2. τ ごとに ex046 の image_quantities（全ての部品）で箱ごとの量を作る（ex046 の TAU を差し替える）．
3. τ ごとに θ を dev の open F で選び直して評価する（ex046 の evaluate）．
4. 残した箱の名前の細かさ（WordNet の深さの平均，答えなしの割合）を求め，図にする．
5. test の1つの箱について，τ ごとの名前の変化を図にする（model の pick_example）．

実験条件の履歴：
- order_090：TAUS = 0.9，0.7，0.5，0.3，0.2，0.1，0.05，0.02，0.01，rules 語彙，全ての部品．
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, PROJECT_ROOT, load_module
from model import TAUS, name_stats, pick_example

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E40_DATA = load_module("ex040")[0]
E46_DATA, E46_MODEL, E46_TRAIN = load_module("ex046")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
FULL = {c: True for c in E46_MODEL.COMPONENTS}
TREE_PATH = os.path.join(PROJECT_ROOT, "datasets", "ex044a_vocab_simple_rules", "rules", "vg_tree.json")


def build_records(coco, splits):
    """
    τ ごとの箱ごとの量（DATASET_DIR にキャッシュする）．

    Args:
        coco (dict): load_coco の戻り値．
        splits (dict): 分割．

    Returns:
        dict[float, dict[str, list[dict]]]: τ → 分割 → 箱の量．
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    paths = {(t, s): os.path.join(DATASET_DIR, f"records_tau{t:g}_{s}.pt") for t in TAUS for s in SPLITS}
    if not all(os.path.exists(p) for p in paths.values()):
        e43 = E46_TRAIN.E43_TRAIN
        e43.DATASET_DIR = E46_DATA.DATASET_DIR
        ctx = e43.Context(coco, splits, json.load(open(TREE_PATH)))
        wrapped = E46_TRAIN.with_alternatives(E46_TRAIN.E30_MODEL)
        for (t, s), path in tqdm(paths.items(), desc="τ", leave=False):
            if os.path.exists(path):
                continue
            E46_TRAIN.TAU = t
            out = []
            for i, (boxes, scores) in ctx.boxes(s).items():
                gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
                out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores,
                            "det": np.array(["OWLv2"] * len(boxes)),
                            **E46_TRAIN.image_quantities(ctx, wrapped, (True, True, True), i, boxes, scores, s)})
            torch.save(out, path)
        del ctx
        torch.cuda.empty_cache()
    return {t: {s: torch.load(paths[(t, s)], weights_only=False) for s in SPLITS} for t in TAUS}


def kept_mask(records, theta):
    """
    θ の後に残した箱．

    Args:
        records (list[dict]): 箱の量．
        theta (dict): evaluate の戻り値（"theta_coco"，"theta_non"）．

    Returns:
        list[np.ndarray]: 画像ごとの残すか（bool）．
    """
    exponents, mode = E46_TRAIN.FULL_VALUES["E"], "split"
    out = []
    for r in records:
        s = E46_TRAIN.E26_MODEL.effective_scores(r, E46_TRAIN.E29_MODEL.judge_scores(r, exponents, E46_TRAIN.DEDUP),
                                                 theta["theta_coco"], theta["theta_non"], mode)
        out.append(np.asarray(s) >= 0)
    return out


def plot_curves(df, fixed, filename="fig_tau.png"):
    """
    τ ごとの名前の細かさ（左．τ = 0.05 で残した test の箱で固定）と正しさ（右）．

    Args:
        df (pd.DataFrame): τ・分割ごとの指標．
        fixed (pd.DataFrame): 固定した箱の τ ごとの細かさ（"tau"，"mean_wn_depth"，"abstain_rate"）．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    f = fixed.sort_values("tau")
    g = f[f.abstain_rate <= 0.1]   # 答えなしが多い τ では，答えた少数の箱だけの平均になり比べられないため描かない
    axes[0].plot(g.tau, g.mean_wn_depth, "-", marker="o", color="C0", label="mean WordNet depth (no-answer rate <= 10%)")
    ax2 = axes[0].twinx()
    ax2.plot(f.tau, f.abstain_rate, "-", marker="s", color="gray", label="no-answer rate")
    ax2.set_ylabel("no-answer rate")
    ax2.set_ylim(0, 1.05)
    for split, ls in (("test", "-"), ("dev", ":")):
        d = df[df.split == split].sort_values("tau")
        for m, c, lab in (("sub_hP", "C1", "hP"), ("sub_hR", "C2", "hR"), ("sub_hF", "C3", "hF"), ("sub_naming_acc", "C4", "naming acc")):
            axes[1].plot(d.tau, d[m], ls, marker="o", color=c, label=f"{lab} ({split})" if split == "test" else None)
    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(0.05, color="k", lw=0.6, ls="--")
    axes[0].set_xlabel("τ (log scale; same boxes at all τ)")
    axes[1].set_xlabel("τ (log scale; dotted: dev, θ re-selected at each τ)")
    axes[0].set_ylabel("mean WordNet depth")
    axes[0].set_title("(a) granularity (test boxes kept at τ = 0.05)")
    axes[0].legend(fontsize=7, loc="upper right")
    ax2.legend(fontsize=7, loc="center right")
    axes[1].set_title("(b) correctness of COCO object names")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def plot_example(coco, key, chain, box, filename="fig_example.png"):
    """
    1つの箱の τ ごとの名前．

    Args:
        coco (dict): load_coco の戻り値．
        key (tuple): (画像ID，箱の番号)．
        chain (list[tuple[float, str]]): (τ，表示の語)（τ の大きい順）．
        box (np.ndarray): 箱（4）．
        filename (str): 保存するファイル名．
    """
    import matplotlib.patches as patches
    image = E19_DATA.load_image(coco, int(key[0]))
    x0, y0, x1, y1 = box
    pad = 0.15 * max(x1 - x0, y1 - y0)
    w, h = image.size
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), gridspec_kw={"width_ratios": [1.3, 1, 1.1]})
    axes[0].imshow(image)
    axes[0].add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=2))
    axes[0].set_title(f"image {key[0]}", fontsize=8)
    axes[1].imshow(image.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))))
    axes[1].set_title("box", fontsize=8)
    lines, prev = [], None
    for t, word in chain:
        mark = "  <- changes" if prev is not None and word != prev else ""
        lines.append(f"tau = {t:<5g}: {word or '(no answer)'}{mark}")
        prev = word
    axes[2].text(0.0, 0.95, "\n".join(lines), va="top", family="monospace", fontsize=9)
    axes[2].set_title("name at each tau (large tau = coarse)", fontsize=9)
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    τ ごとに箱の量を作り，θ を選び直して評価し，細かさと正しさの図と定性の例を作る．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    records = build_records(coco, splits)
    rows, kept = [], {}
    for t in tqdm(TAUS, desc="評価", leave=False):
        E46_TRAIN.OUTPUT_DIR = os.path.join(OUTPUT_DIR, f"tau_{t:g}")
        res = E46_TRAIN.evaluate(FULL, records[t], fine, noncoco, tuple(SPLITS))
        for s in SPLITS:
            mask = kept_mask(records[t][s], res)
            if s == "test":
                kept[t] = mask
            names = [r["out_sub"][k][0] for r, m in zip(records[t][s], mask) for k in np.where(m)[0]]
            rows.append({"tau": t, "split": s, "theta_coco": res["theta_coco"], "theta_non": res["theta_non"], **name_stats(names), **res[s]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    test = records[TAUS[0]]["test"]
    ref = 0.05
    chains, scores = {}, {}
    for j, r in enumerate(test):
        for k in np.where(kept[ref][j])[0]:
            chains[(r["image_id"], int(k))] = [records[t]["test"][j]["out_sub"][k][0] for t in TAUS]
            b = np.asarray(r["boxes"][k], float)
            scores[(r["image_id"], int(k))] = float((b[2] - b[0]) * (b[3] - b[1]))  # 見やすいよう，同じ数なら大きい箱
    fixed = pd.DataFrame([{"tau": t, **name_stats([records[t]["test"][j]["out_sub"][k][0] for j in range(len(test))
                                                     for k in np.where(kept[ref][j])[0]])} for t in TAUS])
    fixed.to_csv(os.path.join(OUTPUT_DIR, "granularity_fixed_boxes_test.csv"), index=False)
    key = pick_example(chains, scores)
    if key is not None:
        j = next(n for n, r in enumerate(test) if r["image_id"] == key[0])
        chain = [(t, records[t]["test"][j]["out_sub"][key[1]][1]) for t in TAUS]
        plot_example(coco, key, chain, test[j]["boxes"][key[1]])
        save_json({"image_id": int(key[0]), "box": key[1], "chain": [[t, w] for t, w in chain]}, os.path.join(OUTPUT_DIR, "example.json"))
    cols = ["tau", "split", "kept_per_image", "abstain_rate", "mean_wn_depth", "sub_hP", "sub_hR", "sub_hF", "sub_naming_acc",
            "sub_finer_acc", "open_f1", "noncoco_name_acc"]
    print(df[[c for c in cols if c in df]].round(3).to_string(), flush=True)
    print("例:", key, flush=True)
    print(fixed.round(3).to_string(), flush=True)
    plot_curves(df, fixed)


if __name__ == "__main__":
    train()
