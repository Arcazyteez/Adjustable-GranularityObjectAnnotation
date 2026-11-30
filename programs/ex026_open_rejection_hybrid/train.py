"""
ex026：式6・θ の選び方の変更（提案1）と，YOLO11x と OWLv2 の箱の組み合わせ（提案2）の評価（order_060）．

学習は行わない．名前の付け方は今の提案手法（Alpha-CLIP crop，T = 1，τ = 0.05）に固定し，箱を残す判定と検出器だけを替える．

条件（itertools.product の全ての組）：
- 検出器 DETECTORS：OWLv2@50（今の提案），YOLO11x（参考），YOLO11x + OWLv2@50（2つの箱の和．重なる箱は nms_contain で1つにする）
- 式6 のスコア SCORE_TYPES（model.py）：coco_mass（今の提案），fine_mass，nonother
- θ の数 THETA_MODES：single（1つ），split（細かい名前が COCO の80クラスかその下位語の箱と，それ以外の箱で別の θ），
  det_split（YOLO11x + OWLv2@50 だけ．YOLO の確信度と OWLv2 の物らしさは尺度が違うため，YOLO11x の箱と OWLv2 の箱で別の θ）
- θ を選ぶ基準 CRITERIA：coco_f1（dev の COCO の F値．これまで通り），open_f1（dev の open F）

評価（test）：
- COCO の指標（ex017 の metrics_func）：80種類の名前の Top-1，適合率，再現率，F値（500枚）
- COCO の物体の細かい名前（ex021 の fine_metrics）：hF，命名の正解率，細かくて正しい割合，人物の再現率
- 80種類以外の物体（ex023）：囲めた割合，名前も正しい割合
- open F（新たに定義．LVIS の注釈がある画像．test 474枚，dev 471枚）：正解は COCO の正解の物体と，LVIS の80種類以外の物体の和．
  箱は IoU 0.5 以上で，名前が正しい正解にだけ対応付ける（COCO の物体は80種類の名前が一致，80種類以外の物体は細かい名前が
  ex023 の exact，finer，coarse_correct）．適合率 = 対応した箱 / 残した箱，再現率 = 対応した正解 / 正解の数．
  注意：LVIS の注釈は全ての物体を網羅しないため，注釈の無い物体を囲んだ箱は誤りとして数えられ，適合率は低めに出る．
差は画像単位の対応のあるブートストラップで，今の提案手法（OWLv2@50，coco_mass，single，coco_f1）と比べる．
"""
import itertools
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, load_instances, load_module
from model import SCORE_TYPES, box_quantities, effective_scores, group_mask, judge_scores

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E21_DATA, E21_MODEL, E21_TRAIN = load_module("ex021")
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
save_json, safe_div, box_iou, greedy_match = E17_TRAIN.save_json, E17_TRAIN.safe_div, E17_TRAIN.box_iou, E17_TRAIN.greedy_match

SEED = 0
SPLITS = ["dev", "test"]
EMB = "AlphaCLIP-ViT-B16_crop"
TAU = 0.05
BUDGET = 50
DETECTORS = {"OWLv2@50": ["OWLv2"], "YOLO11x": ["YOLO11x"], "YOLO11x+OWLv2@50": ["YOLO11x", "OWLv2"]}
THETA_MODES = ["single", "split", "det_split"]   # det_split は2つの検出器の和だけ（YOLO11x と OWLv2 の箱で別の θ）
CRITERIA = ["coco_f1", "open_f1"]
N_THETA = 20
N_BOOTSTRAP = 1000
BASELINE = "OWLv2@50_coco_mass_single_coco_f1"
CORRECT = {"exact", "finer", "coarse_correct"}


def result_dir(experiment, method, condition, seed=SEED):
    """
    結果の保存先 outputs/ex026_open_rejection_hybrid/{実験}/{手法}/{条件}/{seed}/ を返す（作成する）．

    Args:
        experiment (str): 実験名．
        method (str): 手法名．
        condition (str): 条件名．
        seed (int): seed．

    Returns:
        str: ディレクトリのパス．
    """
    d = os.path.join(OUTPUT_DIR, experiment, method, condition, str(seed))
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 箱の量
# ---------------------------------------------------------------------------
def detector_records(pool, coco, splits, dets, thresholds, namer, det, split):
    """
    1つの検出器の画像ごとの箱の量を求める（DATASET_DIR にキャッシュする）．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        dets (dict): ex019 の load_detections の戻り値．
        thresholds (dict[int, float]): 予算 → OWLv2 の閾値．
        namer (TreeNamer): ex020 の命名器．
        det (str): "OWLv2" または "YOLO11x"．
        split (str): 分割．

    Returns:
        dict[int, dict]: 画像ID → "boxes"，"det_scores"，"det"（検出器の名前の配列）と box_quantities の値．
    """
    path = os.path.join(DATASET_DIR, f"records_{det}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    d = dets[(det, split)]
    feats = E19_TRAIN.cached_features(pool, coco, EMB, {i: x["boxes"] for i, x in d.items()}, f"{det}_{split}")
    out = {}
    for i in tqdm(splits[split], desc=f"{det} {split}", leave=False):
        scores = np.asarray(d[i]["scores"], np.float32)
        n = int((scores >= thresholds[BUDGET]).sum()) if det == "OWLv2" else len(scores)
        out[i] = {"boxes": np.asarray(d[i]["boxes"][:n], np.float32).reshape(-1, 4), "det_scores": scores[:n],
                  "det": np.array([det] * n), **box_quantities(namer, feats[i]["feats"][:n], TAU)}
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save(out, path)
    return out


def merge_records(parts, coco, image_ids):
    """
    検出器ごとの箱の量を画像ごとに連結し，COCO の正解を加える．

    Args:
        parts (list[dict[int, dict]]): detector_records の戻り値のリスト．
        coco (dict): load_coco の戻り値．
        image_ids (list[int]): 画像ID．

    Returns:
        list[dict]: 画像ごとの "image_id"，"gt_boxes"，"gt_labels" と連結した箱の量．
    """
    out = []
    for i in image_ids:
        gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
        r = {"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels}
        for key in parts[0][i]:
            vals = [p[i][key] for p in parts]
            r[key] = np.concatenate(vals) if isinstance(vals[0], np.ndarray) else sum(vals, [])
        r["boxes"] = r["boxes"].reshape(-1, 4)
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------
def open_counts(records, scores, noncoco):
    """
    open F の画像ごとの計数（LVIS の注釈がある画像のみ）．

    Args:
        records (list[dict]): merge_records の戻り値．
        scores (list[np.ndarray]): 画像ごとのスコア（0 以上を残す）．
        noncoco (dict[int, list[dict]]): ex023 の noncoco_instances の戻り値．

    Returns:
        np.ndarray: 計数（N×7：正しい箱，残した箱，正解の数，COCO の正しい箱，COCO の正解，80種類以外の正しい箱，80種類以外の正解）．
    """
    out = []
    for r, s in zip(records, scores):
        if r["image_id"] not in noncoco:
            continue
        keep = np.where(s >= 0)[0]
        non = noncoco[r["image_id"]]
        gt = np.concatenate([np.asarray(r["gt_boxes"], np.float32).reshape(-1, 4),
                             np.array([g["box"] for g in non], np.float32).reshape(-1, 4)])
        n_coco = len(r["gt_labels"])
        iou = box_iou(r["boxes"][keep], gt)
        allowed = np.zeros(iou.shape, bool)
        for p, g in zip(*np.where(iou >= 0.5)):
            k = keep[p]
            if g < n_coco:
                allowed[p, g] = r["label"][k] == r["gt_labels"][g]
            else:
                pred = r["out_sub"][k][0]
                allowed[p, g] = pred is not None and E23_TRAIN.instance_score(pred, non[g - n_coco]["synset"])["status"] in CORRECT
        pairs = greedy_match(iou, list(np.argsort(-r["det_scores"][keep], kind="stable")), allowed=allowed)
        tp_coco = sum(g < n_coco for g in pairs.values())
        out.append([len(pairs), len(keep), len(gt), tp_coco, n_coco, len(pairs) - tp_coco, len(non)])
    return np.array(out, np.float64).reshape(-1, 7)


def open_metrics(c):
    """
    open F の計数から指標を求める．

    Args:
        c (np.ndarray): open_counts の戻り値（N×7）．

    Returns:
        dict: "open_precision"，"open_recall"，"open_f1"，"open_recall_coco"，"open_recall_noncoco"．
    """
    s = c.sum(0)
    p, r = safe_div(s[0], s[1]), safe_div(s[0], s[2])
    return {"open_precision": p, "open_recall": r, "open_f1": safe_div(2 * p * r, p + r) if s[0] else 0.0,
            "open_recall_coco": safe_div(s[3], s[4]), "open_recall_noncoco": safe_div(s[5], s[6])}


def coco_f1(records, scores):
    """
    COCO の F値（ex017 の metrics_func．0 以上のスコアの箱を残す）．

    Args:
        records (list[dict]): merge_records の戻り値．
        scores (list[np.ndarray]): 画像ごとのスコア．

    Returns:
        tuple[dict, np.ndarray]: 指標と計数（N×6）．
    """
    recs = [{"gt_boxes": r["gt_boxes"], "gt_labels": r["gt_labels"], "boxes": r["boxes"], "top": r["top"], "scores": s,
             "det_scores": r["det_scores"]} for r, s in zip(records, scores)]
    return E17_TRAIN.metrics_func(recs, 0.0)


def theta_candidates(records, raw, mode):
    """
    θ の候補（−∞ と，dev の有限のスコアの分位点）を箱の組ごとに求める．

    Args:
        records (list[dict]): dev の merge_records の戻り値．
        raw (list[np.ndarray]): dev の judge_scores の戻り値．
        mode (str): model の group_mask の mode．

    Returns:
        dict[str, list[float]]: "all"，"coco"（1つ目の組），"non"（それ以外）→ θ の候補．
    """
    out = {}
    for name, sel in (("all", None), ("coco", True), ("non", False)):
        s = np.concatenate([x[np.isfinite(x) & ((group_mask(r, mode) == sel) if sel is not None else True)]
                            for r, x in zip(records, raw)])
        out[name] = [-np.inf] + sorted(set(np.quantile(s, np.linspace(0, 0.98, N_THETA)).tolist())) if len(s) else [-np.inf]
    return out


def theta_search(records, raw, noncoco, mode):
    """
    dev で θ の候補の全ての組について COCO の F値と open F を求める．

    Args:
        records (list[dict]): dev の merge_records の戻り値．
        raw (list[np.ndarray]): dev の judge_scores の戻り値．
        noncoco (dict): dev の noncoco_instances の戻り値．
        mode (str): "single" または "split"．

    Returns:
        pd.DataFrame: "theta_coco"，"theta_non"，"coco_f1"，"open_f1" などの表．
    """
    cand = theta_candidates(records, raw, mode)
    pairs = [(t, t) for t in cand["all"]] if mode == "single" else list(itertools.product(cand["coco"], cand["non"]))
    rows = []
    for tc, tn in tqdm(pairs, desc=f"θ {mode}", leave=False):
        s = [effective_scores(r, x, tc, tn, mode) for r, x in zip(records, raw)]
        m, _ = coco_f1(records, s)
        rows.append({"theta_coco": tc, "theta_non": tn, "coco_f1": m["f1"], **open_metrics(open_counts(records, s, noncoco))})
    return pd.DataFrame(rows)


def test_metrics(records, scores, fine, noncoco):
    """
    1つの条件の全ての指標と，ブートストラップ用の計数を求める．

    Args:
        records (list[dict]): merge_records の戻り値．
        scores (list[np.ndarray]): effective_scores の戻り値．
        fine (dict): ex020 の fine_instances の戻り値．
        noncoco (dict): ex023 の noncoco_instances の戻り値．

    Returns:
        tuple[dict, dict]: 指標，"coco"（N×6），"sub"（N×3），"open"（N×7）の計数．
    """
    m, c_coco = coco_f1(records, scores)
    sub, c_sub = E21_TRAIN.fine_metrics(records, scores, 0.0, fine, "out_sub")
    c_open = open_counts(records, scores, noncoco)
    outs, per_image = E23_TRAIN.pipeline_outputs(records, noncoco, scores, 0.0)
    nm, _, _ = E23_TRAIN.evaluate(noncoco, outs)
    n_found = sum(len(v) for v in outs.values())
    out = {**{k: m[k] for k in ("top1_acc", "precision", "recall", "f1")}, **{f"sub_{k}": v for k, v in sub.items()},
           **open_metrics(c_open), "noncoco_recall": safe_div(n_found, nm["n_instances"]), "noncoco_name_acc": nm["name_acc"],
           "noncoco_fine_acc": nm["fine_acc"], "kept_per_image": float(np.mean([(s >= 0).sum() for s in scores]))}
    return out, {"coco": c_coco, "sub": c_sub, "open": c_open}


def evaluate_condition(name, records, fine, noncoco, score_type, mode):
    """
    1つの (検出器, スコア, θ の数) について，dev で θ を2つの基準で選び，dev と test の指標を保存する．

    Args:
        name (str): 手法名（検出器_スコア_θ の数）．
        records (dict[str, list[dict]]): 分割 → merge_records の戻り値．
        fine (dict[str, dict]): 分割 → fine_instances の戻り値．
        noncoco (dict[str, dict]): 分割 → noncoco_instances の戻り値．
        score_type (str): 式6 のスコア．
        mode (str): θ の数．

    Returns:
        dict: 基準 → {"theta_coco"，"theta_non"，"dev"，"test"，"counts"（test の計数）}．
    """
    base = os.path.join(OUTPUT_DIR, "E1_judge", name)
    raw = {s: [judge_scores(r, score_type) for r in records[s]] for s in SPLITS}
    curve_path = os.path.join(base, "theta_search_dev.csv")
    if os.path.exists(curve_path):
        curve = pd.read_csv(curve_path)
    else:
        curve = theta_search(records["dev"], raw["dev"], noncoco["dev"], mode)
        os.makedirs(base, exist_ok=True)
        curve.to_csv(curve_path, index=False)
    out = {}
    for crit in CRITERIA:
        best = curve.loc[curve[crit].idxmax()]
        tc, tn = float(best["theta_coco"]), float(best["theta_non"])
        res = {"theta_coco": tc, "theta_non": tn}
        for split in SPLITS:
            s = [effective_scores(r, x, tc, tn, mode) for r, x in zip(records[split], raw[split])]
            m, counts = test_metrics(records[split], s, fine[split], noncoco[split])
            d = result_dir("E1_judge", name, f"{crit}_{split}")
            save_json({"score_type": score_type, "theta_mode": mode, "criterion": crit, "theta_coco": tc, "theta_non": tn,
                       "split": split, **m}, os.path.join(d, "metrics.json"))
            for k, v in counts.items():
                np.save(os.path.join(d, f"counts_{k}.npy"), v)
            res[split] = m
            if split == "test":
                res["counts"] = counts
        out[crit] = res
    return out


# ---------------------------------------------------------------------------
# 検定と図
# ---------------------------------------------------------------------------
def f_from_counts(c, kind):
    """
    計数の和から F値を求める．

    Args:
        c (np.ndarray): 計数（"coco" は N×6，"open" は N×7）．
        kind (str): "coco" または "open"．

    Returns:
        float: F値．
    """
    s = c.sum(0)
    tp, n_pred, n_gt = (s[3], s[4], s[5]) if kind == "coco" else (s[0], s[1], s[2])
    p, r = safe_div(tp, n_pred), safe_div(tp, n_gt)
    return safe_div(2 * p * r, p + r) if tp else 0.0


def paired_bootstrap_f(ca, cb, kind, n=N_BOOTSTRAP, seed=SEED):
    """
    画像単位の対応のあるブートストラップで F値の差（b − a）を検定する．

    Args:
        ca (np.ndarray): 手法 a の計数．
        cb (np.ndarray): 手法 b の計数（同じ画像の順序）．
        kind (str): "coco" または "open"．
        n (int): 再標本化の回数．
        seed (int): 乱数シード．

    Returns:
        dict: "diff"，"ci95"，"p_value"．
    """
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(ca), len(ca))
        diffs.append(f_from_counts(cb[idx], kind) - f_from_counts(ca[idx], kind))
    diffs = np.array(diffs)
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"diff": f_from_counts(cb, kind) - f_from_counts(ca, kind),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "p_value": float(max(p, 1 / n))}


def significance(results):
    """
    全ての条件と今の提案手法（BASELINE）の差を，COCO の F値，hF，open F で検定する．

    Args:
        results (dict): 手法名_基準 → 結果（"counts" を持つ）．

    Returns:
        pd.DataFrame: 検定の表．
    """
    a = results[BASELINE]["counts"]
    rows = []
    for name, r in results.items():
        if name == BASELINE:
            continue
        b = r["counts"]
        rows.append({"b": name, **{f"coco_f1_{k}": v for k, v in paired_bootstrap_f(a["coco"], b["coco"], "coco").items()},
                     **{f"open_f1_{k}": v for k, v in paired_bootstrap_f(a["open"], b["open"], "open").items()},
                     **{f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(a["sub"], b["sub"]).items()}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_judge", "paired_bootstrap_test.csv"), index=False)
    return df


def plot_summary(df, filename="fig_summary.png"):
    """
    主な条件の test の結果（COCO の F値，open F，hF，80種類以外の物体の囲めた割合と名前も正しい割合）を並べた図を保存する．

    Args:
        df (pd.DataFrame): test の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    t = df.set_index("method")
    panels = [("f1", "COCO の F値"), ("open_f1", "open F（COCO＋LVIS）"), ("sub_hF", "COCO の物体の hF"),
              ("sub_finer_acc", "COCO の物体：細かくて正しい"), ("noncoco_recall", "80種類以外：囲めた（最終出力）"),
              ("noncoco_name_acc", "80種類以外：名前も正しい（最終出力）")]
    colors = ["#C00000" if m == BASELINE else "#4C72B0" if m.startswith("YOLO11x+") else "#7F7F7F" if m.startswith("YOLO11x_")
              else "#DD8452" for m in t.index]
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    for ax, (col, title) in zip(axes.ravel(), panels):
        ax.barh(range(len(t)), t[col], color=colors)
        ax.axvline(t.loc[BASELINE, col], color="#C00000", ls="--", lw=1)
        ax.set_yticks(range(len(t)), t.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title)
    fig.suptitle("ex026（test）．赤：今の提案（OWLv2@50，coco_mass，θ 1つ，COCO の F値で選択），橙：OWLv2@50，灰：YOLO11x，青：YOLO11x + OWLv2@50")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=120)
    plt.close(fig)


def plot_tradeoff(df, filename="fig_tradeoff.png"):
    """
    COCO の F値（横軸）と80種類以外の物体の囲めた割合（縦軸，最終出力）の関係を，条件ごとの点で示す図を保存する（test）．

    Args:
        df (pd.DataFrame): test の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 7))
    style = {"OWLv2@50": ("#DD8452", "o"), "YOLO11x": ("#7F7F7F", "s"), "YOLO11x+OWLv2@50": ("#4C72B0", "^")}
    for det, (color, marker) in style.items():
        t = df[df.detector == det]
        ax.scatter(t["f1"], t["noncoco_recall"], c=color, marker=marker, s=50, label=det, alpha=0.8)
    b = df[df.method == BASELINE].iloc[0]
    ax.scatter([b["f1"]], [b["noncoco_recall"]], c="#C00000", marker="*", s=300, label="今の提案", zorder=5)
    for name in ("YOLO11x+OWLv2@50_fine_mass_det_split_open_f1", "YOLO11x+OWLv2@50_coco_mass_single_coco_f1",
                 "OWLv2@50_nonother_single_open_f1"):
        r = df[df.method == name].iloc[0]
        ax.annotate(name, (r["f1"], r["noncoco_recall"]), fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("COCO の F値（test）")
    ax.set_ylabel("80種類以外の物体を囲めた割合（最終出力，test）")
    ax.set_title("ex026：COCO の F値と80種類以外の物体の再現率の関係")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    全ての条件を評価し，表，検定，図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_judge"), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    pool = E19_TRAIN.EmbedderPool()
    namer = E20_MODEL.TreeNamer(pool.get(EMB), E20_DATA.build_tree(), [s for _, s in E19_DATA.coco80_vocab()])
    per_det = {(d, s): detector_records(pool, coco, splits, dets, thresholds, namer, d, s)
               for d, s in itertools.product(["OWLv2", "YOLO11x"], SPLITS)}
    results, rows = {}, []
    for (det_name, parts), score_type, mode in itertools.product(DETECTORS.items(), SCORE_TYPES, THETA_MODES):
        if mode == "det_split" and len(parts) == 1:
            continue
        records = {s: merge_records([per_det[(p, s)] for p in parts], coco, splits[s]) for s in SPLITS}
        name = f"{det_name}_{score_type}_{mode}"
        res = evaluate_condition(name, records, fine, noncoco, score_type, mode)
        for crit, r in res.items():
            results[f"{name}_{crit}"] = r
            rows.append({"method": f"{name}_{crit}", "detector": det_name, "score_type": score_type, "theta_mode": mode,
                         "criterion": crit, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"],
                         "dev_coco_f1": r["dev"]["f1"], "dev_open_f1": r["dev"]["open_f1"], **r["test"]})
        print(name, {c: (round(r["test"]["f1"], 3), round(r["test"]["open_f1"], 3), round(r["test"]["noncoco_recall"], 3))
                     for c, r in res.items()})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_judge", "summary_test.csv"), index=False)
    cols = ["method", "kept_per_image", "f1", "top1_acc", "open_f1", "open_recall_noncoco", "sub_hF", "sub_finer_acc",
            "sub_person_recall", "noncoco_recall", "noncoco_name_acc"]
    print(df[cols].round(3).to_string())
    sig = significance(results)
    print(sig[["b", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff", "sub_hF_p_value"]]
          .round(3).to_string())
    plot_summary(df)
    plot_tradeoff(df)
    ref = json.load(open(os.path.join(E21_DATA.OUTPUT_DIR, "E3_detector", "OWLv2@50_Alpha-crop_proposed", "summary.json")))
    print("ex021 の今の提案手法の test の F値（再現の確認）：", round(ref["f1"]["test"]["f1"], 4))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["figures"]:      # 保存した表から図だけを作り直す
        plot_tradeoff(pd.read_csv(os.path.join(OUTPUT_DIR, "E1_judge", "summary_test.csv")))
    else:
        train()
