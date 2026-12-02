"""
ex038：視覚言語モデルを使わない箱の選別（式6）の改善（order_073）．学習は行わない．

流れは OWLv2@50 → Alpha-CLIP（80種類の名前と細かい名前，WordNet∩VG の木）→ 式6 で，視覚言語モデル（Qwen2.5-VL）は使わない．
箱ごとの量は ex030 の採用した組み合わせのキャッシュを使う．

- E1_diagnosis：今の提案の重複の除去の後に残った箱を，正解との関係で分類し（ex037 と同じ5つ），θ の前後の数と，各量（o，m_coco，m_fine，
  m_nonother，スコア）で正しい箱とその他の箱を分ける AUC を箱の組ごとに求める．
- E2_search：dev で θ を選ぶ．重複の除去（DEDUPS）と，80種類以外の名前の箱の物らしさ o^a·m_coco^b·m_fine^g·m_nonother^d（NON_GRID）の
  全ての組み合わせを探す．θ は3つの基準で選ぶ：strict（open F が最大），keep（COCO の F値を基準から COCO_TOL 以上下げない中で
  open F が最大），keep80（80種類の名前の箱だけで数えた COCO の F値（COCO F80）を基準から COCO_TOL 以上下げない中で open F が最大）．
- E3_test：基準（今の提案，ex030）と，dev で選んだ条件を test で比べ，画像単位の対応のあるブートストラップ（1000回）で検定する．
  視覚言語モデルを使う流れ（ex035 の提案，ex037 の M4）の値は ex037 の結果から参考として並べる．
"""
import itertools
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from data import OUTPUT_DIR, load_instances, load_module, load_records, lvis_verified
from model import COCO_EXPONENTS, dedup_scores, group_score

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E30_DATA = load_module("ex030")[0]
E36_TRAIN = load_module("ex036")[2]
E37_DATA, E37_MODEL, E37_TRAIN = load_module("ex037")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
N_THETA = 12
COCO_TOL = 0.005
FACTORS = ["o", "m_coco", "m_fine", "m_nonother", "score"]
DEDUPS = ["coco_label", "alpha_fine"]
NON_GRID = list(itertools.product([1, 2], [0, 1], [0, 1], [0, 1]))  # 80種類以外の名前の箱の (a, b, g, d)
CRITERIA = ["strict", "keep", "keep80"]
BASELINE = "基準（今の提案，ex030）"
E26_TRAIN.N_THETA = N_THETA


# ---------------------------------------------------------------------------
# 共通
# ---------------------------------------------------------------------------
def cond_name(cond):
    """
    条件名．

    Args:
        cond (dict): "dedup"，"non"（80種類以外の名前の箱の (a, b, g, d)）．

    Returns:
        str: 名前（例：alpha_fine_o1_mc0_mf1_mn0）．
    """
    a, b, g, d = cond["non"]
    return f"{cond['dedup']}_o{a}_mc{b}_mf{g}_mn{d}"


def raw_scores(records, cond):
    """
    重複の除去の後の物らしさ（除いた箱は −∞）．

    Args:
        records (list[dict]): 箱ごとの量．
        cond (dict): "dedup"，"non"．

    Returns:
        list[np.ndarray]: 画像ごとのスコア．
    """
    return [dedup_scores(r, group_score(r, cond["non"]), cond["dedup"]) for r in records]


def theta_scores(records, raw, theta):
    """
    θ の後のスコア（0 以上を残す）．

    Args:
        records (list[dict]): 箱ごとの量．
        raw (list[np.ndarray]): raw_scores の戻り値．
        theta (dict): "theta_coco"，"theta_non"．

    Returns:
        list[np.ndarray]: 画像ごとのスコア．
    """
    return [E26_MODEL.effective_scores(r, x, theta["theta_coco"], theta["theta_non"], "split") for r, x in zip(records, raw)]


def coco80_f1(records, scores):
    """
    COCO F80（80種類の名前の箱だけで数えた COCO の F値）とその計数．

    Args:
        records (list[dict]): 箱ごとの量．
        scores (list[np.ndarray]): θ の後のスコア．

    Returns:
        tuple[dict, np.ndarray]: 指標と計数（N×6）．
    """
    return E26_TRAIN.coco_f1(records, E37_TRAIN.coco80_scores(records, scores))


# ---------------------------------------------------------------------------
# E1：分析
# ---------------------------------------------------------------------------
def classify_boxes(records, raw, scores, noncoco):
    """
    重複の除去の後に残った箱の分類と量（LVIS の注釈がある画像のみ．分類は ex037 の box_class と同じ）．

    Args:
        records (list[dict]): 箱ごとの量（"verif" を含む）．
        raw (list[np.ndarray]): 重複の除去の後のスコア．
        scores (list[np.ndarray]): θ の後のスコア．
        noncoco (dict): noncoco_instances の戻り値．

    Returns:
        pd.DataFrame: 箱ごとの "image_id"，"group"（coco/non），"cls"，"kept"，FACTORS．
    """
    rows = []
    for r, x, s in zip(records, raw, scores):
        if r["image_id"] not in noncoco:
            continue
        non = noncoco[r["image_id"]]
        boxes = np.asarray(r["boxes"]).reshape(-1, 4)
        iou_n = E26_TRAIN.box_iou(boxes, np.array([g["box"] for g in non], np.float32).reshape(-1, 4))
        iou_c = E26_TRAIN.box_iou(boxes, np.asarray(r["gt_boxes"], np.float32).reshape(-1, 4))
        for k in np.where(np.isfinite(x))[0]:
            rows.append({"image_id": r["image_id"], "group": "coco" if r["coco_name"][k] else "non",
                         "cls": E37_TRAIN.box_class(r, k, iou_n, iou_c, non), "kept": bool(s[k] >= 0), "o": r["det_scores"][k],
                         "m_coco": r["coco_mass"][k], "m_fine": r["fine_mass"][k], "m_nonother": r["nonother"][k], "score": x[k]})
    return pd.DataFrame(rows)


def factor_auc(boxes):
    """
    箱の組ごとに，各量で正しい箱（COCO の名前の箱は on_coco_gt，80種類以外の名前の箱は tp_non）とその他の箱を分ける AUC．

    Args:
        boxes (pd.DataFrame): classify_boxes の戻り値．

    Returns:
        pd.DataFrame: "group"，"n_pos"，"n_neg"，FACTORS の AUC．
    """
    rows = []
    for group, positive in (("coco", "on_coco_gt"), ("non", "tp_non")):
        b = boxes[boxes.group == group]
        rows.append({"group": group, "n_pos": int((b.cls == positive).sum()), "n_neg": int((b.cls != positive).sum()),
                     **{f: E37_TRAIN.auc(b.cls == positive, b[f]) for f in FACTORS}})
    return pd.DataFrame(rows)


def run_diagnosis(recs, noncoco, theta0):
    """
    E1_diagnosis：今の提案の箱の分類と AUC（dev・test）．

    Args:
        recs (dict): 分割 → 箱ごとの量．
        noncoco (dict): 分割 → noncoco_instances．
        theta0 (dict): 今の提案の θ．

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 分類の表，AUC の表．
    """
    d = os.path.join(OUTPUT_DIR, "E1_diagnosis")
    os.makedirs(d, exist_ok=True)
    cond = {"dedup": "coco_label", "non": list(COCO_EXPONENTS)}
    tables, aucs = [], []
    for split in SPLITS:
        r = recs[split]
        raw = raw_scores(r, cond)
        b = classify_boxes(r, raw, theta_scores(r, raw, theta0), noncoco[split])
        tables.append(E37_TRAIN.class_table(b).assign(split=split))
        aucs.append(factor_auc(b).assign(split=split))
    table, auc_df = pd.concat(tables), pd.concat(aucs)
    table.to_csv(os.path.join(d, "box_classes.csv"), index=False)
    auc_df.to_csv(os.path.join(d, "factor_auc.csv"), index=False)
    print(table.to_string(), flush=True)
    print(auc_df.round(3).to_string(), flush=True)
    return table, auc_df


# ---------------------------------------------------------------------------
# E2：θ の探索
# ---------------------------------------------------------------------------
def theta_curve(records, raw, noncoco):
    """
    dev で θ の候補の全ての組について，COCO の F値，COCO F80，open F を求める．

    Args:
        records (list[dict]): 箱ごとの量（dev）．
        raw (list[np.ndarray]): raw_scores の戻り値．
        noncoco (dict): dev の noncoco_instances．

    Returns:
        pd.DataFrame: "theta_coco"，"theta_non"，"coco_f1"，"coco80_f1"，"open_*"．
    """
    cand = E26_TRAIN.theta_candidates(records, raw, "split")
    rows = []
    for tc, tn in itertools.product(cand["coco"], cand["non"]):
        s = theta_scores(records, raw, {"theta_coco": tc, "theta_non": tn})
        rows.append({"theta_coco": tc, "theta_non": tn, "coco_f1": E26_TRAIN.coco_f1(records, s)[0]["f1"],
                     "coco80_f1": coco80_f1(records, s)[0]["f1"],
                     **E26_TRAIN.open_metrics(E26_TRAIN.open_counts(records, s, noncoco))})
    return pd.DataFrame(rows)


def select_theta(curve, refs):
    """
    3つの基準で θ を選ぶ（strict：open F が最大，keep：COCO の F値の制約，keep80：COCO F80 の制約）．

    Args:
        curve (pd.DataFrame): theta_curve の戻り値．
        refs (dict): "coco_f1"，"coco80_f1" → 基準（今の提案）の dev の値．

    Returns:
        dict[str, dict]: 基準 → {"theta_coco"，"theta_non"，"dev_coco_f1"，"dev_coco80_f1"，"dev_open_f1"}．
    """
    out = {}
    for crit in CRITERIA:
        col = {"strict": None, "keep": "coco_f1", "keep80": "coco80_f1"}[crit]
        c = curve if col is None else curve[curve[col] >= refs[col] - COCO_TOL]
        c = c if len(c) else curve
        b = c.loc[c.open_f1.idxmax()]
        out[crit] = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non), "dev_coco_f1": float(b.coco_f1),
                     "dev_coco80_f1": float(b.coco80_f1), "dev_open_f1": float(b.open_f1)}
    return out


def run_condition(cond, records, noncoco, refs):
    """
    1つの条件の dev の θ の探索と選択（θ の探索の表があれば，θ の選択だけをやり直す）．

    Args:
        cond (dict): "dedup"，"non"．
        records (list[dict]): dev の箱ごとの量．
        noncoco (dict): dev の noncoco_instances．
        refs (dict): select_theta の refs．

    Returns:
        dict: cond に "theta" を加えたもの．
    """
    d = os.path.join(OUTPUT_DIR, "E2_search", cond_name(cond))
    csv = os.path.join(d, "theta_search_dev.csv")
    if os.path.exists(csv):
        curve = pd.read_csv(csv)
    else:
        os.makedirs(d, exist_ok=True)
        curve = theta_curve(records, raw_scores(records, cond), noncoco)
        curve.to_csv(csv, index=False)
    out = cond | {"theta": select_theta(curve, refs)}
    save_json(out, os.path.join(d, "selected.json"))
    return out


def run_search(recs, noncoco, refs):
    """
    E2_search：DEDUPS × NON_GRID の全ての条件を dev で探す．

    Args:
        recs (dict): 分割 → 箱ごとの量．
        noncoco (dict): 分割 → noncoco_instances．
        refs (dict): select_theta の refs．

    Returns:
        list[dict]: 全ての条件の結果．
    """
    conds = [{"dedup": dd, "non": list(g)} for dd, g in itertools.product(DEDUPS, NON_GRID)]
    results = [run_condition(c, recs["dev"], noncoco["dev"], refs) for c in tqdm(conds, desc="θ の探索", leave=False)]
    rows = [{"condition": cond_name(x), "dedup": x["dedup"]} | {f"{crit}_{k}": v for crit, t in x["theta"].items() for k, v in t.items()}
            for x in results]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E2_search", "summary_dev.csv"), index=False)
    print(df.sort_values("strict_dev_open_f1", ascending=False).round(4).head(12).to_string(), flush=True)
    return results


def best(results, crit, dedup=None):
    """
    基準で選んだ θ の dev の open F が最大の条件．

    Args:
        results (list[dict]): run_search の結果．
        crit (str): CRITERIA のいずれか．
        dedup (str | None): 重複の除去を限る場合はその名前．

    Returns:
        dict: 条件．
    """
    return max([x for x in results if dedup is None or x["dedup"] == dedup], key=lambda x: x["theta"][crit]["dev_open_f1"])


# ---------------------------------------------------------------------------
# E3：test
# ---------------------------------------------------------------------------
def test_methods(results, theta0):
    """
    test で比べる手法．

    Args:
        results (list[dict]): run_search の結果．
        theta0 (dict): 今の提案の θ．

    Returns:
        list[tuple[str, dict, dict]]: (手法名, 条件, θ)．
    """
    adopted = [x for x in results if x["non"] == list(COCO_EXPONENTS)]
    fine = next(x for x in adopted if x["dedup"] == "alpha_fine")
    b = {crit: best(results, crit) for crit in CRITERIA}
    return [(BASELINE, {"dedup": "coco_label", "non": list(COCO_EXPONENTS)}, theta0),
            ("＋重複の除去を細かい名前で（strict）", fine, fine["theta"]["strict"]),
            ("＋組ごとの物らしさ（strict）", b["strict"], b["strict"]["theta"]["strict"]),
            ("＋組ごとの物らしさ（keep）", b["keep"], b["keep"]["theta"]["keep"]),
            ("＋組ごとの物らしさ（keep80）", b["keep80"], b["keep80"]["theta"]["keep80"])]


def evaluate(records, cond, theta, fine, noncoco):
    """
    1つの手法の全ての指標と，ブートストラップ用の計数．

    Args:
        records (list[dict]): 箱ごとの量．
        cond (dict): 条件．
        theta (dict): θ．
        fine (dict): fine_instances．
        noncoco (dict): noncoco_instances．

    Returns:
        tuple[dict, dict]: 指標，計数（"coco"，"coco80"，"sub"，"open"）．
    """
    raw = raw_scores(records, cond)
    s = theta_scores(records, raw, theta)
    m, cnt = E26_TRAIN.test_metrics(records, s, fine, noncoco)
    m80, c80 = coco80_f1(records, s)
    non_kept = float(np.mean([((x >= 0) & ~np.asarray(r["coco_name"], bool)).sum() for r, x in zip(records, s)]))
    out = (m | {f"coco80_{k}": m80[k] for k in ("precision", "recall", "f1")} | E36_TRAIN.loss_stages(records, raw, s, noncoco)
           | {"non_kept_per_image": non_kept})
    return out, cnt | {"coco80": c80}


def significance(counts, a, b):
    """
    2つの手法の差の画像単位の対応のあるブートストラップ．

    Args:
        counts (dict): 手法名 → evaluate の計数．
        a (str): 比べる元の手法名．
        b (str): 手法名．

    Returns:
        dict: 差と p 値．
    """
    ca, cb = counts[a], counts[b]
    p = E37_TRAIN.prefixed
    return {"a": a, "b": b, **p(E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco"), "coco_f1_"),
            **p(E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco"), "coco80_f1_"),
            **p(E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open"), "open_f1_"),
            **p(E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"]), "sub_hF_")}


def run_test(recs, fine, noncoco, methods):
    """
    E3_test：手法を dev と test で評価し，test で基準に対する差を検定する．

    Args:
        recs (dict): 分割 → 箱ごとの量．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．
        methods (list[tuple]): test_methods の戻り値．

    Returns:
        pd.DataFrame: 表．
    """
    rows, counts = [], {}
    for (name, cond, th), split in tqdm(list(itertools.product(methods, SPLITS)), desc="test", leave=False):
        m, cnt = evaluate(recs[split], cond, th, fine[split], noncoco[split])
        rows.append({"method": name, "split": split, "condition": cond_name(cond), "theta_coco": th["theta_coco"],
                     "theta_non": th["theta_non"], **m})
        if split == "test":
            counts[name] = cnt
    df = pd.DataFrame(rows)
    d = os.path.join(OUTPUT_DIR, "E3_test")
    os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, "summary.csv"), index=False)
    names = [m[0] for m in methods]
    sig = pd.DataFrame([significance(counts, BASELINE, n) for n in names[1:]] + [significance(counts, names[1], n) for n in names[2:]])
    sig.to_csv(os.path.join(d, "paired_bootstrap_test.csv"), index=False)
    cols = ["method", "split", "condition", "kept_per_image", "non_kept_per_image", "f1", "coco80_f1", "open_f1", "sub_hF", "noncoco_recall",
            "noncoco_name_acc", "cover_dedup", "cover_theta"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["a", "b", "coco_f1_diff", "coco_f1_p_value", "coco80_f1_diff", "coco80_f1_p_value", "open_f1_diff", "open_f1_p_value",
               "sub_hF_diff", "sub_hF_p_value"]].round(3).to_string(), flush=True)
    return df


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def vlm_reference():
    """
    視覚言語モデルを使う流れの test の値（ex037 の E3_test から．参考）．

    Returns:
        pd.DataFrame: "method"，"f1"，"coco80_f1"，"open_f1"，"sub_hF"，"noncoco_recall"，"noncoco_name_acc"．
    """
    path = os.path.join(E37_DATA.OUTPUT_DIR, "E3_test", "summary.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    t = pd.read_csv(path)
    t = t[(t.split == "test") & t.method.isin(["基準（ex035 の提案）", "＋組ごとの物らしさ"])].copy()
    t["method"] = t.method.map({"基準（ex035 の提案）": "参考：Qwen で名前（ex035）", "＋組ごとの物らしさ": "参考：Qwen を式6 にも（ex037 の M4）"})
    return t[["method", "f1", "coco80_f1", "open_f1", "sub_hF", "noncoco_recall", "noncoco_name_acc"]]


def plot_summary(test, auc_df, filename="fig_summary.png"):
    """
    (a) 80種類以外の名前の箱の各量の AUC（dev），(b) test の手法ごとの指標．

    Args:
        test (pd.DataFrame): run_test の戻り値．
        auc_df (pd.DataFrame): run_diagnosis の AUC の表．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 2]})
    for k, group in enumerate(("coco", "non")):
        a = auc_df[(auc_df.split == "dev") & (auc_df.group == group)].iloc[0]
        axes[0].bar(np.arange(len(FACTORS)) + (k - 0.5) * 0.4, [a[f] for f in FACTORS], 0.4, label=f"{group}-named boxes")
    axes[0].axhline(0.5, color="gray", lw=0.8, ls="--")
    axes[0].set_xticks(np.arange(len(FACTORS)), FACTORS, rotation=20)
    axes[0].set_ylim(0.3, 1.0)
    axes[0].set_ylabel("AUC (correct vs other boxes)")
    axes[0].set_title("(a) factor AUC, no VLM (dev)")
    axes[0].legend(fontsize=8)
    t = test[test.split == "test"].reset_index(drop=True)
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F"), ("sub_hF", "hF"), ("noncoco_recall", "non-COCO covered"),
            ("noncoco_name_acc", "non-COCO name correct"))
    w = 0.8 / len(t)
    for j, (_, r) in enumerate(t.iterrows()):
        axes[1].bar(np.arange(len(cols)) + (j - (len(t) - 1) / 2) * w, [r[c] for c, _ in cols], w, label=f"M{j + 1}")
    axes[1].set_xticks(np.arange(len(cols)), [n for _, n in cols], rotation=15)
    axes[1].set_title("(b) test: M1 current, M2 +fine-name dedup, M3 +group score (strict), M4 (keep), M5 (keep80)", fontsize=9)
    axes[1].legend(fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def baseline_theta():
    """
    今の提案（ex030 の採用した組み合わせ）の θ．

    Returns:
        dict: "theta_coco"，"theta_non"．
    """
    m = json.load(open(os.path.join(E30_DATA.OUTPUT_DIR, "E2_pipeline", "split_abstain_open_max", "test", str(SEED), "metrics.json")))
    return {"theta_coco": m["theta_coco"], "theta_non": m["theta_non"]}


def train():
    """
    E1〜E3 を実行する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    verified = lvis_verified()
    recs = {sp: [E37_TRAIN.add_verif(r, verified) for r in load_records(sp)] for sp in SPLITS}
    theta0 = baseline_theta()
    _, auc_df = run_diagnosis(recs, noncoco, theta0)
    base = {"dedup": "coco_label", "non": list(COCO_EXPONENTS)}
    s0 = theta_scores(recs["dev"], raw_scores(recs["dev"], base), theta0)
    refs = {"coco_f1": E26_TRAIN.coco_f1(recs["dev"], s0)[0]["f1"], "coco80_f1": coco80_f1(recs["dev"], s0)[0]["f1"]}
    print("基準の dev：", refs, flush=True)
    results = run_search(recs, noncoco, refs)
    methods = test_methods(results, theta0)
    save_json({"refs": refs, "methods": [{"method": m[0], "condition": m[1], "theta": m[2]} for m in methods]},
              os.path.join(OUTPUT_DIR, "E2_search", "selected.json"))
    test = run_test(recs, fine, noncoco, methods)
    ref = vlm_reference()
    ref.to_csv(os.path.join(OUTPUT_DIR, "E3_test", "vlm_reference_test.csv"), index=False)
    print(ref.round(3).to_string(), flush=True)
    plot_summary(test, auc_df)


if __name__ == "__main__":
    train()
