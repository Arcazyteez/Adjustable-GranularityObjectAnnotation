"""
ex040c：θ の候補を細かくした COCO の F値を下げない θ の選び方（order_079）．学習は行わない．

- 対象：alpha（今の提案）と alpha+cooc_non（λ = 0.25，0.5．ex040a の箱ごとの量）．
- θ の候補の数：model の N_THETAS（15 は ex040a の θ の探索結果，30，50 は本実験で dev で求める）．
- θ の選び方：ex040b の CRITERIA（open，keep（幅 0.005），keep0（幅 0））．COCO の F値の基準は今の提案
  （alpha，N_THETA = 15，open）の dev の COCO の F値．
- 評価：ex040b と同じ．今の提案との差を test で画像単位の対応のあるブートストラップ（1000回）で検定する．
  test を見て λ を選ばないよう，選び方と候補の数ごとに dev の open F で λ を選んだ結果（dev_choice.csv）も保存する．

実験条件の履歴：
- order_079：N_THETAS = [15, 30, 50]，λ = 0.25，0.5．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from data import OUTPUT_DIR, load_module
from model import N_THETAS, choose_by_dev

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E26_TRAIN = load_module("ex026")[2]
E29_MODEL = load_module("ex029")[1]
E40_DATA, E40_TRAIN = load_module("ex040")[0], load_module("ex040")[2]
E40A_DATA, E40A_MODEL = load_module("ex040a")[0], load_module("ex040a")[1]
E40B_MODEL, E40B_TRAIN = load_module("ex040b")[1], load_module("ex040b")[2]
E40B_TRAIN.OUTPUT_DIR = OUTPUT_DIR  # evaluate の結果を本実験の出力先に保存する
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
COOC = [E40A_MODEL.method_name(lam) for lam in (0.25, 0.5)]
METHODS = ["alpha"] + COOC
REFERENCE = ("alpha", "open", 15)


def theta_curve(method, n_theta, records, raw, noncoco):
    """
    dev の θ の候補の全ての組の COCO の F値と open F（N_THETA = 15 は ex040a の結果．それ以外は求めて保存する）．

    Args:
        method (str): 方法．
        n_theta (int): θ の候補の数．
        records (list[dict]): dev の箱の量．
        raw (list): dev の式6 のスコア．
        noncoco (dict): dev の noncoco_instances．

    Returns:
        pd.DataFrame: θ の探索結果．
    """
    if n_theta == 15:
        return pd.read_csv(os.path.join(E40A_DATA.OUTPUT_DIR, method, "theta_search_dev.csv"))
    d = os.path.join(OUTPUT_DIR, method, f"n{n_theta}")
    path = os.path.join(d, "theta_search_dev.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    os.makedirs(d, exist_ok=True)
    E26_TRAIN.N_THETA = n_theta
    curve = E26_TRAIN.theta_search(records, raw, noncoco, E40_TRAIN.JUDGE[2])
    curve.to_csv(path, index=False)
    return curve


def significance(results):
    """
    今の提案との差の検定（test，画像単位の対応のあるブートストラップ）．

    Args:
        results (dict[tuple[str, str, int], dict]): (方法，選び方，候補の数) → ex040b の evaluate の戻り値．

    Returns:
        pd.DataFrame: 組み合わせごとの COCO の F値，open F，hF の差と p 値．
    """
    ca = results[REFERENCE]["counts"]
    rows = []
    for (m, c, n), r in results.items():
        if (m, c, n) == REFERENCE:
            continue
        row = {"method": m, "criterion": c, "n_theta": n}
        row |= {f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco"], r["counts"]["coco"], "coco").items()}
        row |= {f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["open"], r["counts"]["open"], "open").items()}
        row |= {f"sub_hF_{k}": v for k, v in load_module("ex020")[2].paired_bootstrap_hf(ca["sub"], r["counts"]["sub"]).items()}
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(df, filename="fig_summary.png"):
    """
    θ の候補の数ごとの test の COCO の F値，hF，80種類以外の物体の名前も正しい割合（選び方 keep0 と open，方法ごと）．

    Args:
        df (pd.DataFrame): 方法・選び方・候補の数・分割ごとの指標．
        filename (str): 保存するファイル名．
    """
    cols = (("f1", "COCO F"), ("sub_hF", "hF"), ("open_f1", "open F"), ("noncoco_name_acc", "non-COCO name correct"))
    fig, axes = plt.subplots(1, len(cols), figsize=(15, 4.6))
    ref = df[(df.method == "alpha") & (df.criterion == "open") & (df.n_theta == 15) & (df.split == "test")].iloc[0]
    for ax, (c, name) in zip(axes, cols):
        for j, m in enumerate(METHODS):
            for crit, ls in (("open", "--"), ("keep", ":"), ("keep0", "-")):
                d = df[(df.method == m) & (df.criterion == crit) & (df.split == "test")].sort_values("n_theta")
                ax.plot(d.n_theta, d[c], ls, marker="o", color=f"C{j}", label=f"{m} / {crit}")
        ax.axhline(ref[c], color="gray", lw=0.8)
        ax.set_xticks(N_THETAS)
        ax.set_xlabel("N_THETA")
        ax.set_title(f"{name} (test)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    θ の候補の数・方法・選び方ごとに式6 を評価し，今の提案と比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    exponents, dedup = E40_TRAIN.JUDGE[0], E40_TRAIN.JUDGE[1]
    ref_curve = pd.read_csv(os.path.join(E40A_DATA.OUTPUT_DIR, "alpha", "theta_search_dev.csv"))
    coco_ref = float(E40B_MODEL.select_theta(ref_curve, 0, None).coco_f1)
    results = {}
    for m in tqdm(METHODS, desc="方法", leave=False):
        records = {s: E40B_TRAIN.load_records(m, s) for s in SPLITS}
        raw = {s: [E29_MODEL.judge_scores(r, exponents, dedup) for r in records[s]] for s in SPLITS}
        for n in N_THETAS:
            curve = theta_curve(m, n, records["dev"], raw["dev"], noncoco["dev"])
            for crit, tol in E40B_MODEL.CRITERIA.items():
                row = E40B_MODEL.select_theta(curve, coco_ref, tol)
                results[(m, crit, n)] = E40B_TRAIN.evaluate(f"{m}/n{n}", crit, row, records, raw, fine, noncoco)
    save_json({"coco_ref_dev": coco_ref, "n_thetas": N_THETAS, "criteria": E40B_MODEL.CRITERIA}, os.path.join(OUTPUT_DIR, "config.json"))
    df = pd.DataFrame([{"method": m, "criterion": c, "n_theta": n, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"],
                        **r[s]} for (m, c, n), r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    choice = pd.DataFrame([{"criterion": c, "n_theta": n, "chosen": choose_by_dev(df, c, n, COOC)}
                           for c in E40B_MODEL.CRITERIA for n in N_THETAS])
    choice.to_csv(os.path.join(OUTPUT_DIR, "dev_choice.csv"), index=False)
    sig = significance(results)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    cols = ["method", "criterion", "n_theta", "split", "kept_per_image", "f1", "open_f1", "sub_hF", "sub_naming_acc", "noncoco_recall",
            "noncoco_name_acc"]
    print(f"基準の dev の COCO の F値: {coco_ref:.4f}", flush=True)
    print(df[cols].round(3).to_string(), flush=True)
    print(choice.to_string(), flush=True)
    print(sig[["method", "criterion", "n_theta", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff",
               "sub_hF_p_value"]].round(3).to_string(), flush=True)
    plot_summary(df)


if __name__ == "__main__":
    train()
