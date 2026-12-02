"""
ex040b：COCO の F値を下げない θ の選び方（order_078）．学習は行わない．

- 対象：alpha（今の提案）と alpha+cooc_non（Alpha-CLIP だけ，共起の補正を80種類以外の名前の箱に限る，λ = 0.25，0.5，1.0）．
  箱ごとの量と dev の θ の探索結果は ex040a のものを使う（式6 のスコアは ex040 の judge と同じ）．
- θ の選び方：model の CRITERIA（open，keep，keep0）．基準は alpha（open）の dev の COCO の F値．
- 評価：ex040a と同じ指標．alpha（open）との差を test で画像単位の対応のあるブートストラップ（1000回）で検定する．

実験条件の履歴：
- order_078：CRITERIA = open，keep（幅 0.005），keep0（幅 0）．λ = 0.25，0.5，1.0．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import OUTPUT_DIR, load_module
from model import CRITERIA, select_theta

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E29_MODEL = load_module("ex029")[1]
E30_DATA = load_module("ex030")[0]
E40_DATA, E40_TRAIN = load_module("ex040")[0], load_module("ex040")[2]
E40A_DATA, E40A_MODEL = load_module("ex040a")[0], load_module("ex040a")[1]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
METHODS = ["alpha"] + [E40A_MODEL.method_name(lam) for lam in E40A_MODEL.LAMBDAS]
REFERENCE = ("alpha", "open")
# 図（b）に描く組み合わせ（同じ θ が選ばれた組み合わせは重複するため除く）
SHOW = [("alpha", "open"), ("alpha+cooc_non_l0.25", "open"), ("alpha+cooc_non_l0.25", "keep0"), ("alpha+cooc_non_l0.5", "keep"),
        ("alpha+cooc_non_l1", "keep")]


def load_records(method, split):
    """
    箱ごとの量を読み込む（alpha は ex030，それ以外は ex040a のキャッシュ）．

    Args:
        method (str): METHODS のいずれか．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの箱の量．
    """
    if method == "alpha":
        return torch.load(os.path.join(E30_DATA.DATASET_DIR, f"records_split_{E40_TRAIN.RULE}_{split}.pt"), weights_only=False)
    return torch.load(os.path.join(E40A_DATA.DATASET_DIR, f"records_{method}_{split}.pt"), weights_only=False)


def evaluate(method, crit, row, records, raw, fine, noncoco):
    """
    選んだ θ で dev と test の指標を求めて保存する．

    Args:
        method (str): 方法．
        crit (str): θ の選び方．
        row (pd.Series): 選んだ θ の行．
        records (dict[str, list[dict]]): 分割 → 箱の量．
        raw (dict[str, list]): 分割 → 式6 のスコア．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．

    Returns:
        dict: "theta_coco"，"theta_non"，"dev"，"test"（指標），"counts"（test の計数）．
    """
    mode = E40_TRAIN.JUDGE[2]
    res = {"theta_coco": float(row.theta_coco), "theta_non": float(row.theta_non)}
    d = os.path.join(OUTPUT_DIR, method, crit)
    os.makedirs(d, exist_ok=True)
    for split in SPLITS:
        s = [E26_MODEL.effective_scores(r, x, row.theta_coco, row.theta_non, mode) for r, x in zip(records[split], raw[split])]
        m, counts = E26_TRAIN.test_metrics(records[split], s, fine[split], noncoco[split])
        save_json({"method": method, "criterion": crit, "split": split, **res, **m}, os.path.join(d, f"metrics_{split}.json"))
        res[split] = m
        if split == "test":
            res["counts"] = counts
    return res


def significance(results):
    """
    alpha（open）との差の検定（test，画像単位の対応のあるブートストラップ）．

    Args:
        results (dict[tuple[str, str], dict]): (方法，選び方) → evaluate の戻り値．

    Returns:
        pd.DataFrame: 方法・選び方ごとの COCO の F値，open F，hF の差と p 値．
    """
    ca = results[REFERENCE]["counts"]
    rows = []
    for (m, c), r in results.items():
        if (m, c) == REFERENCE:
            continue
        row = {"method": m, "criterion": c}
        row |= {f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco"], r["counts"]["coco"], "coco").items()}
        row |= {f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["open"], r["counts"]["open"], "open").items()}
        row |= {f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(ca["sub"], r["counts"]["sub"]).items()}
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(df, curves, coco_ref, filename="fig_summary.png"):
    """
    dev の θ の組ごとの COCO の F値と open F（左，λ = 0.25 と alpha）と，test の選び方ごとの指標（右）．

    Args:
        df (pd.DataFrame): 方法・選び方・分割ごとの指標．
        curves (dict[str, pd.DataFrame]): 方法 → dev の θ の探索結果．
        coco_ref (float): 基準の dev の COCO の F値．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 3]})
    for m, mk in (("alpha", "o"), (E40A_MODEL.method_name(0.25), "s")):
        c = curves[m]
        axes[0].scatter(c.coco_f1, c.open_f1, s=6, alpha=0.4, marker=mk, label=m)
        for crit in CRITERIA:
            r = df[(df.method == m) & (df.criterion == crit) & (df.split == "dev")].iloc[0]
            axes[0].scatter(r.f1, r.open_f1, s=60, marker=mk, edgecolor="k")
            axes[0].annotate(crit, (r.f1, r.open_f1), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axes[0].axvline(coco_ref, color="gray", ls=":", lw=1)
    axes[0].set_xlim(coco_ref - 0.04, coco_ref + 0.02)
    axes[0].set_ylim(curves["alpha"].open_f1.max() - 0.03, curves["alpha"].open_f1.max() + 0.01)
    axes[0].set_xlabel("COCO F (dev)")
    axes[0].set_ylabel("open F (dev)")
    axes[0].set_title("(a) θ pairs on dev")
    axes[0].legend(fontsize=7)
    test = pd.concat([df[(df.split == "test") & (df.method == m) & (df.criterion == c)] for m, c in SHOW]).reset_index(drop=True)
    cols = (("f1", "COCO F"), ("open_f1", "open F"), ("sub_hF", "hF"), ("noncoco_recall", "non-COCO covered"),
            ("noncoco_name_acc", "non-COCO name correct"))
    w = 0.8 / len(test)
    for j, (_, r) in enumerate(test.iterrows()):
        axes[1].bar(np.arange(len(cols)) + (j - (len(test) - 1) / 2) * w, [r[c] for c, _ in cols], w,
                    label=f"{r['method']} / {r['criterion']}")
    axes[1].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[1].set_title("(b) Alpha-CLIP only (test)")
    axes[1].set_ylim(0, 0.7)
    axes[1].legend(fontsize=7, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    各方法・各 θ の選び方で式6 を評価し，今の提案（alpha，open）と比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    exponents, dedup = E40_TRAIN.JUDGE[0], E40_TRAIN.JUDGE[1]
    curves = {m: pd.read_csv(os.path.join(E40A_DATA.OUTPUT_DIR, m, "theta_search_dev.csv")) for m in METHODS}
    coco_ref = float(select_theta(curves["alpha"], 0, None).coco_f1)
    results = {}
    for m in tqdm(METHODS, desc="方法", leave=False):
        records = {s: load_records(m, s) for s in SPLITS}
        raw = {s: [E29_MODEL.judge_scores(r, exponents, dedup) for r in records[s]] for s in SPLITS}
        for crit, tol in CRITERIA.items():
            results[(m, crit)] = evaluate(m, crit, select_theta(curves[m], coco_ref, tol), records, raw, fine, noncoco)
    save_json({"coco_ref_dev": coco_ref, "criteria": CRITERIA}, os.path.join(OUTPUT_DIR, "config.json"))
    df = pd.DataFrame([{"method": m, "criterion": c, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
                       for (m, c), r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    sig = significance(results)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    cols = ["method", "criterion", "split", "kept_per_image", "f1", "open_f1", "sub_hF", "sub_naming_acc", "noncoco_recall",
            "noncoco_name_acc"]
    print(f"基準の dev の COCO の F値: {coco_ref:.4f}", flush=True)
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["method", "criterion", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff",
               "sub_hF_p_value"]].round(3).to_string(), flush=True)
    plot_summary(df, curves, coco_ref)


if __name__ == "__main__":
    train()
