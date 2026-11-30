"""
ex029：式6 のスコアの組み合わせと重複の除去の評価（order_063）．

学習は行わない．名前の付け方は採用した基準（OWLv2@50 + Alpha-CLIP crop + person を下げる処理 G = 0.1，T = 1，τ = 0.05．ex028 の low_harm）に固定する．
- 基準（baseline）：今の式6（α = β = 1，γ = δ = 0），重複の除去は coco_label，θ は1つで dev の COCO の F値で選ぶ（ex028 の low_harm の coco_f1 と同じ）
- 探索：スコアの指数 EXPONENTS（21通り）× 重複の除去 DEDUPS（2通り）× θ を2つ（細かい名前が COCO のクラスかその下位語の箱と，それ以外の箱）
  θ の候補は箱の組ごとに dev のスコアの分位点15通りと −∞（16 × 16 通り）
- 選び方（dev．全ての組から1つを選ぶ）：
  - open_f1：open F が最大
  - noncoco_at_coco：COCO の F値が基準の dev の値から 0.01 以上下がらない範囲で，80種類以外の物体の open の再現率が最大（同じなら open F が大きい方）
評価（test）は ex026 の test_metrics（COCO の F値，hF，open F，人物の再現率，80種類以外の物体の最終出力）．差は基準との画像単位の対応のあるブートストラップで検定する．
θ の探索は組ごとに独立だが，順に1つずつ行う（N_PROC = 1）．はじめは multiprocessing（fork，4並列）で行ったが，
4つの作業プロセスが CPU 0% のまま約3時間50分止まった（fork の時点で親プロセスのライブラリが保持していたロックによるデッドロックと考えられる）ため，
並列化をやめた．GPU は使わない．
"""
import multiprocessing as mp
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from data import OUTPUT_DIR, load_instances, load_module, load_records
from model import DEDUPS, EXPONENTS, judge_scores, score_name

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_DATA, E26_MODEL, E26_TRAIN = load_module("ex026")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
N_THETA = 15
N_PROC = 1          # 4並列（fork）はデッドロックしたため1にした
COCO_F1_MARGIN = 0.01
BASE = ((1, 1, 0, 0), "coco_label")
STATE = {}


def combo_name(exponents, dedup):
    """
    (指数, 重複の除去) の組の名前．

    Args:
        exponents (tuple[float]): (α, β, γ, δ)．
        dedup (str): 重複の除去．

    Returns:
        str: 組の名前．
    """
    return f"{score_name(exponents)}_{dedup}"


def scores_for(records, exponents, dedup, t_coco, t_non, mode):
    """
    全ての画像の判定のスコア（0 以上を残す）．

    Args:
        records (list[dict]): 画像ごとの箱の量．
        exponents (tuple[float]): (α, β, γ, δ)．
        dedup (str): 重複の除去．
        t_coco (float): COCO の名前の箱の θ．
        t_non (float): それ以外の箱の θ．
        mode (str): "single" または "split"．

    Returns:
        list[np.ndarray]: 画像ごとのスコア．
    """
    return [E26_MODEL.effective_scores(r, judge_scores(r, exponents, dedup), t_coco, t_non, mode) for r in records]


def search(args):
    """
    1つの組の dev の θ の探索（マルチプロセスの作業）．結果を CSV に保存する．

    Args:
        args (tuple): (指数, 重複の除去, θ の数)．

    Returns:
        pd.DataFrame: θ の組ごとの dev の指標（"combo" 列つき）．
    """
    exponents, dedup, mode = args
    name = combo_name(exponents, dedup) + ("" if mode == "split" else "_single")
    path = os.path.join(OUTPUT_DIR, "E1_judge", "search", f"{name}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    E26_TRAIN.N_THETA = N_THETA
    records, noncoco = STATE["records"]["dev"], STATE["noncoco"]["dev"]
    raw = [judge_scores(r, exponents, dedup) for r in records]
    curve = E26_TRAIN.theta_search(records, raw, noncoco, mode).assign(combo=name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    curve.to_csv(path, index=False)
    return curve


def evaluate(name, exponents, dedup, t_coco, t_non, mode, criterion):
    """
    選んだ条件の dev と test の指標を求めて保存する．

    Args:
        name (str): 結果の名前．
        exponents (tuple[float]): (α, β, γ, δ)．
        dedup (str): 重複の除去．
        t_coco (float): COCO の名前の箱の θ．
        t_non (float): それ以外の箱の θ．
        mode (str): θ の数．
        criterion (str): 選び方．

    Returns:
        dict: "dev"，"test" の指標と "counts"（test の計数）．
    """
    out = {}
    for split in SPLITS:
        s = scores_for(STATE["records"][split], exponents, dedup, t_coco, t_non, mode)
        m, counts = E26_TRAIN.test_metrics(STATE["records"][split], s, STATE["fine"][split], STATE["noncoco"][split])
        d = os.path.join(OUTPUT_DIR, "E1_judge", name, f"{criterion}_{split}", str(SEED))
        os.makedirs(d, exist_ok=True)
        save_json({"exponents": list(exponents), "dedup": dedup, "theta_mode": mode, "theta_coco": t_coco, "theta_non": t_non,
                   "criterion": criterion, "split": split, **m}, os.path.join(d, "metrics.json"))
        for k, v in counts.items():
            np.save(os.path.join(d, f"counts_{k}.npy"), v)
        out[split] = m
        if split == "test":
            out["counts"] = counts
    return out


def select_rows(dev, base_dev_f1):
    """
    dev の探索結果から，2つの選び方で行を選ぶ．

    Args:
        dev (pd.DataFrame): 全ての組の dev の探索結果．
        base_dev_f1 (float): 基準の dev の COCO の F値．

    Returns:
        dict[str, pd.Series]: 選び方 → 選んだ行．COCO の F値の条件を満たす θ が無い組では "noncoco_at_coco" を含めない．
    """
    out = {"open_f1": dev.loc[dev.open_f1.idxmax()]}
    ok = dev[dev.coco_f1 >= base_dev_f1 - COCO_F1_MARGIN]
    if len(ok):
        out["noncoco_at_coco"] = ok.sort_values(["open_recall_noncoco", "open_f1"], ascending=False).iloc[0]
    return out


def parse_combo(name):
    """
    組の名前から指数と重複の除去を取り出す．

    Args:
        name (str): combo_name の戻り値．

    Returns:
        tuple[tuple[float], str]: 指数，重複の除去．
    """
    for exponents in EXPONENTS:
        for dedup in DEDUPS:
            if combo_name(exponents, dedup) == name:
                return exponents, dedup
    raise KeyError(name)


def plot_tradeoff(dev_best, test_rows, filename="fig_tradeoff.png"):
    """
    組ごとに dev で選んだ条件（2つの選び方）の test の COCO の F値と80種類以外の物体の最終出力の再現率を点で示す図を保存する．

    Args:
        dev_best (pd.DataFrame): 組ごとの test の表．
        test_rows (pd.DataFrame): 基準と全体で選んだ条件の test の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 7))
    for (crit, dedup), t in dev_best.groupby(["criterion", "dedup"]):
        ax.scatter(t["f1"], t["noncoco_recall"], s=40, alpha=0.7, marker="o" if crit == "open_f1" else "^",
                   label=f"{crit}，{dedup}")
    for _, r in test_rows.iterrows():
        ax.scatter([r["f1"]], [r["noncoco_recall"]], s=250, marker="*", c="#C00000" if r["name"] == "baseline" else "k", zorder=5)
        ax.annotate(r["name"], (r["f1"], r["noncoco_recall"]), xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("COCO の F値（test）")
    ax.set_ylabel("80種類以外の物体を囲めた割合（最終出力，test）")
    ax.set_title("ex029：式6 のスコアの組み合わせ（組ごとに dev で選んだ条件）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    基準と全ての組の θ を dev で探し，選んだ条件を test で評価し，表，検定，図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_judge"), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    STATE.update({"records": {s: load_records(s) for s in SPLITS}, "fine": fine, "noncoco": noncoco})
    base_curve = search((BASE[0], BASE[1], "single"))
    b = base_curve.loc[base_curve.coco_f1.idxmax()]
    base = evaluate("baseline", BASE[0], BASE[1], b.theta_coco, b.theta_non, "single", "coco_f1")
    jobs = [(e, d, "split") for e in EXPONENTS for d in DEDUPS]
    if N_PROC > 1:
        with mp.get_context("fork").Pool(N_PROC) as pool:
            curves = pool.map(search, jobs)
    else:
        curves = [search(j) for j in tqdm(jobs, desc="θ の探索", leave=False)]
    dev = pd.concat(curves, ignore_index=True)
    rows, results = [], {"baseline": base}
    rows.append({"name": "baseline", "combo": combo_name(*BASE) + "_single", "criterion": "coco_f1",
                 "theta_coco": b.theta_coco, "theta_non": b.theta_non, "dev_coco_f1": base["dev"]["f1"], **base["test"]})
    per_combo = []
    for combo, g in dev.groupby("combo"):
        exponents, dedup = parse_combo(combo)
        for crit, r in select_rows(g, base["dev"]["f1"]).items():
            res = evaluate(combo, exponents, dedup, r.theta_coco, r.theta_non, "split", crit)
            per_combo.append({"combo": combo, "exponents": exponents, "dedup": dedup, "criterion": crit, "theta_coco": r.theta_coco,
                              "theta_non": r.theta_non, "dev_coco_f1": res["dev"]["f1"], "dev_open_f1": res["dev"]["open_f1"],
                              "dev_open_recall_noncoco": res["dev"]["open_recall_noncoco"], **res["test"]})
            results[(combo, crit)] = res
    per_combo = pd.DataFrame(per_combo)
    per_combo.to_csv(os.path.join(OUTPUT_DIR, "E1_judge", "per_combo_test.csv"), index=False)
    for crit, r in select_rows(dev, base["dev"]["f1"]).items():
        res = results[(r.combo, crit)]
        rows.append({"name": f"selected_{crit}", "combo": r.combo, "criterion": crit, "theta_coco": r.theta_coco,
                     "theta_non": r.theta_non, "dev_coco_f1": res["dev"]["f1"], **res["test"]})
        results[f"selected_{crit}"] = res
    test = pd.DataFrame(rows)
    test.to_csv(os.path.join(OUTPUT_DIR, "E1_judge", "summary_test.csv"), index=False)
    sig = []
    for name in ("selected_open_f1", "selected_noncoco_at_coco"):
        a, c = base["counts"], results[name]["counts"]
        sig.append({"b": name, **{f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["coco"], c["coco"], "coco").items()},
                    **{f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["open"], c["open"], "open").items()},
                    **{f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(a["sub"], c["sub"]).items()}})
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(OUTPUT_DIR, "E1_judge", "paired_bootstrap_test.csv"), index=False)
    cols = ["name", "combo", "theta_coco", "theta_non", "kept_per_image", "f1", "top1_acc", "open_f1", "open_recall_noncoco",
            "sub_hF", "sub_finer_acc", "sub_person_recall", "noncoco_recall", "noncoco_name_acc", "noncoco_fine_acc"]
    print(test[cols].round(3).to_string())
    print(sig[["b", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff", "sub_hF_p_value"]]
          .round(3).to_string())
    top = per_combo.sort_values("dev_open_f1", ascending=False)
    print(top[["combo", "criterion", "dev_coco_f1", "dev_open_f1", "f1", "open_f1", "noncoco_recall", "noncoco_name_acc"]]
          .head(12).round(3).to_string())
    plot_tradeoff(per_combo, test)


if __name__ == "__main__":
    train()
