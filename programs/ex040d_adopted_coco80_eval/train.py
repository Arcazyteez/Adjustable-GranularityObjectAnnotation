"""
ex040d：採用した方法（Alpha-CLIP だけ，共起の補正を80種類以外の名前の箱に限る，λ = 0.25，θ は dev の open F，N_THETA = 15）を，
前の提案（ex030 の採用）と比べて COCO F80 でも評価する（order_080）．学習は行わない．

- θ は ex040a で選んだもの（選び直さない）．
- 指標：今までの指標（COCO の F値，open F，hF，80種類以外の物体）に加えて COCO F80（適合率，再現率，F値）．dev と test の両方．
- 検定：採用した方法と前の提案の差を test で画像単位の対応のあるブートストラップ（1000回）で検定する．

実験条件の履歴：
- order_080：PREVIOUS = alpha，ADOPTED = alpha+cooc_non_l0.25．
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import OUTPUT_DIR, load_module
from model import ADOPTED, PREVIOUS, coco80_scores

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E29_MODEL = load_module("ex029")[1]
E40_DATA, E40_TRAIN = load_module("ex040")[0], load_module("ex040")[2]
E40A_DATA = load_module("ex040a")[0]
E40B_TRAIN = load_module("ex040b")[2]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
NAMES = {PREVIOUS: "previous (ex030)", ADOPTED: "adopted (cooc on non-COCO names)"}


def adopted_theta(method):
    """
    ex040a で dev の open F で選んだ θ．

    Args:
        method (str): 方法．

    Returns:
        tuple[float, float]: (θ_coco，θ_non)．
    """
    with open(os.path.join(E40A_DATA.OUTPUT_DIR, method, "metrics_test.json")) as f:
        m = json.load(f)
    return m["theta_coco"], m["theta_non"]


def evaluate(method, fine, noncoco):
    """
    1つの方法の dev と test の指標（COCO F80 を含む）と，test の計数．

    Args:
        method (str): 方法．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．

    Returns:
        dict: "theta_coco"，"theta_non"，"dev"，"test"（指標），"counts"（test の計数．"coco80" を含む）．
    """
    exponents, dedup, mode = E40_TRAIN.JUDGE[:3]
    tc, tn = adopted_theta(method)
    res = {"theta_coco": tc, "theta_non": tn}
    d = os.path.join(OUTPUT_DIR, method)
    os.makedirs(d, exist_ok=True)
    for split in SPLITS:
        records = E40B_TRAIN.load_records(method, split)
        raw = [E29_MODEL.judge_scores(r, exponents, dedup) for r in records]
        s = [E26_MODEL.effective_scores(r, x, tc, tn, mode) for r, x in zip(records, raw)]
        m, counts = E26_TRAIN.test_metrics(records, s, fine[split], noncoco[split])
        m80, c80 = E26_TRAIN.coco_f1(records, coco80_scores(records, s))
        m |= {f"coco80_{k}": m80[k] for k in ("precision", "recall", "f1")}
        m["coco80_kept_per_image"] = float(np.mean([(x >= 0).sum() for x in coco80_scores(records, s)]))  # ex026 と同じくスコア ≥ 0 を残す箱とする
        save_json({"method": method, "split": split, **res, **m}, os.path.join(d, f"metrics_{split}.json"))
        res[split] = m
        if split == "test":
            res["counts"] = counts | {"coco80": c80}
    return res


def significance(a, b):
    """
    採用した方法と前の提案の差の検定（test，画像単位の対応のあるブートストラップ）．

    Args:
        a (dict): 前の提案の evaluate の戻り値．
        b (dict): 採用した方法の evaluate の戻り値．

    Returns:
        pd.DataFrame: 指標ごとの差，信頼区間，p 値．
    """
    ca, cb = a["counts"], b["counts"]
    rows = [{"metric": "coco_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco")},
            {"metric": "coco80_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco")},
            {"metric": "open_f1", **E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open")},
            {"metric": "sub_hF", **E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"])}]
    return pd.DataFrame(rows)


def plot_summary(df, filename="fig_summary.png"):
    """
    前の提案と採用した方法の test の指標．

    Args:
        df (pd.DataFrame): 方法・分割ごとの指標．
        filename (str): 保存するファイル名．
    """
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F"), ("sub_hF", "hF"),
            ("noncoco_recall", "non-COCO covered"), ("noncoco_name_acc", "non-COCO name correct"))
    test = df[df.split == "test"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.38
    for j, (_, r) in enumerate(test.iterrows()):
        x = np.arange(len(cols)) + (j - 0.5) * w
        vals = [r[c] for c, _ in cols]
        ax.bar(x, vals, w, label=NAMES[r["method"]])
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(cols)), [n for _, n in cols])
    ax.set_title("Alpha-CLIP only, pipeline without VLM (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    前の提案と採用した方法を COCO F80 を含む指標で評価し，比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    results = {m: evaluate(m, fine, noncoco) for m in (PREVIOUS, ADOPTED)}
    df = pd.DataFrame([{"method": m, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
                       for m, r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    sig = significance(results[PREVIOUS], results[ADOPTED])
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    cols = ["method", "split", "kept_per_image", "coco80_kept_per_image", "precision", "recall", "f1", "coco80_precision", "coco80_recall",
            "coco80_f1", "open_f1", "sub_hF", "sub_naming_acc", "noncoco_recall", "noncoco_name_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig.round(3).to_string(), flush=True)
    plot_summary(df)


if __name__ == "__main__":
    train()
