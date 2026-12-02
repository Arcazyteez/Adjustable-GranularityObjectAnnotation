"""
ex041：重複の除去の箱の選び方と誤りの分析（order_081）．学習は行わない．

- E1（誤りの分析）：前の提案（alpha）と今の提案（alpha+cooc_non_l0.25）で，ex040a の θ で残した COCO の名前の箱（COCO F80 の予測）を
  model の ERROR_TYPES に分けて数える（dev，test）．
- E2（重複の除去の比較）：今の提案の箱ごとの量で，重複の除去を score（今），largest，union，wbf，score_area（κ ごと）に替え，
  式6 の θ を dev の open F で選び直して評価する（ex040d と同じ指標）．score_area の κ は dev の open F で選ぶ．
  score（今の方法）との差を test で画像単位の対応のあるブートストラップ（1000回）で検定する．

実験条件の履歴：
- order_081：BOX_RULES = score，largest，union，wbf，KAPPAS = 0.25，0.5，1.0，N_THETA = 15，式6 は ex030 の open_max．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from data import OUTPUT_DIR, load_module
from model import BOX_RULES, ERROR_TYPES, KAPPAS, classify_box, dedup_boxes

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E29_MODEL = load_module("ex029")[1]
E40_DATA, E40_TRAIN = load_module("ex040")[0], load_module("ex040")[2]
E40B_TRAIN = load_module("ex040b")[2]
E40D_MODEL, E40D_TRAIN = load_module("ex040d")[1], load_module("ex040d")[2]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
N_THETA = 15
EXPONENTS, DEDUP, MODE = E40_TRAIN.JUDGE[0], E40_TRAIN.JUDGE[1], E40_TRAIN.JUDGE[2]
PREVIOUS, ADOPTED = E40D_MODEL.PREVIOUS, E40D_MODEL.ADOPTED


# ---------------------------------------------------------------------------
# E1：誤りの分析
# ---------------------------------------------------------------------------
def image_errors(record, scores, noncoco_boxes):
    """
    1枚の画像の，残した COCO の名前の箱の誤りの種類．

    Args:
        record (dict): 箱ごとの量．
        scores (np.ndarray): θ の後のスコア（K）．
        noncoco_boxes (np.ndarray): 80種類以外の物体の正解の箱（H×4）．

    Returns:
        list[str]: 残した COCO の名前の箱ごとの誤りの種類．
    """
    keep = np.where((np.asarray(scores) >= 0) & np.asarray(record["coco_name"], bool))[0]
    if len(keep) == 0:
        return []
    boxes = np.asarray(record["boxes"], np.float64)[keep]
    labels = [record["top"][k][0] for k in keep]
    gt_boxes, gt_labels = np.asarray(record["gt_boxes"], np.float64).reshape(-1, 4), list(record["gt_labels"])
    order = list(np.argsort(-np.asarray(record["det_scores"])[keep], kind="stable"))
    iou = E17_TRAIN.box_iou(boxes, gt_boxes)
    same = np.array([[l == g for g in gt_labels] for l in labels], bool).reshape(len(labels), len(gt_labels))
    pairs = E17_TRAIN.greedy_match(iou, order, allowed=same)
    matched = set(pairs.values())
    return [classify_box(boxes[p], labels[p], p in pairs, gt_boxes, gt_labels, matched, noncoco_boxes) for p in range(len(keep))]


def run_errors(noncoco):
    """
    前の提案と今の提案の誤りの種類の数（E1）．

    Args:
        noncoco (dict): 分割 → noncoco_instances．

    Returns:
        pd.DataFrame: "method"，"split"，"error"，"count"，"per_image"．
    """
    rows = []
    for method in (PREVIOUS, ADOPTED):
        tc, tn = E40D_TRAIN.adopted_theta(method)
        for split in SPLITS:
            records = E40B_TRAIN.load_records(method, split)
            types = []
            for r in records:
                s = E26_MODEL.effective_scores(r, E29_MODEL.judge_scores(r, EXPONENTS, DEDUP), tc, tn, MODE)
                nb = np.array([x["box"] for x in noncoco[split].get(r["image_id"], [])], np.float64).reshape(-1, 4)
                types += image_errors(r, s, nb)
            c = pd.Series(types).value_counts()
            rows += [{"method": method, "split": split, "error": e, "count": int(c.get(e, 0)), "per_image": c.get(e, 0) / len(records)}
                     for e in ERROR_TYPES]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E2：重複の除去の比較
# ---------------------------------------------------------------------------
def variant_records(records, rule, kappa):
    """
    重複の除去を替えた箱ごとの量と式6 のスコア．

    Args:
        records (list[dict]): 今の提案の箱ごとの量．
        rule (str): BOX_RULES のいずれか，または "score_area"．
        kappa (float): score_area の κ．

    Returns:
        tuple[list[dict], list[np.ndarray]]: 箱の位置を替えた箱ごとの量，重複を除いた式6 のスコア．
    """
    out, raw = [], []
    for r in records:
        s = E29_MODEL.combined_score(r, EXPONENTS)
        if len(s) == 0:
            out.append(r)
            raw.append(np.asarray(s, np.float64))
            continue
        keep, boxes = dedup_boxes(r["boxes"], E29_MODEL.dedup_groups(r, DEDUP), s, rule, kappa)
        out.append(r | {"boxes": boxes.astype(np.float32)})
        raw.append(np.where(keep, s, -np.inf))
    return out, raw


def evaluate_variant(name, rule, kappa, fine, noncoco):
    """
    1つの重複の除去で θ を dev の open F で選び，dev と test の指標を求める．

    Args:
        name (str): 条件の名前（保存先）．
        rule (str): BOX_RULES のいずれか，または "score_area"．
        kappa (float): score_area の κ．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．

    Returns:
        dict: "theta_coco"，"theta_non"，"dev"，"test"（指標），"counts"（test の計数）．
    """
    d = os.path.join(OUTPUT_DIR, "E2_dedup", name)
    os.makedirs(d, exist_ok=True)
    built = {s: variant_records(E40B_TRAIN.load_records(ADOPTED, s), rule, kappa) for s in SPLITS}
    path = os.path.join(d, "theta_search_dev.csv")
    if os.path.exists(path):
        curve = pd.read_csv(path)
    else:
        E26_TRAIN.N_THETA = N_THETA
        curve = E26_TRAIN.theta_search(built["dev"][0], built["dev"][1], noncoco["dev"], MODE)
        curve.to_csv(path, index=False)
    b = curve.loc[curve.open_f1.idxmax()]
    res = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non)}
    for split in SPLITS:
        recs, raw = built[split]
        s = [E26_MODEL.effective_scores(r, x, b.theta_coco, b.theta_non, MODE) for r, x in zip(recs, raw)]
        m, counts = E26_TRAIN.test_metrics(recs, s, fine[split], noncoco[split])
        m80, c80 = E26_TRAIN.coco_f1(recs, E40D_MODEL.coco80_scores(recs, s))
        m |= {f"coco80_{k}": m80[k] for k in ("precision", "recall", "f1")}
        save_json({"name": name, "rule": rule, "kappa": kappa, "split": split, **res, **m}, os.path.join(d, f"metrics_{split}.json"))
        res[split] = m
        if split == "test":
            res["counts"] = counts | {"coco80": c80}
    return res


def significance(results, ref="score"):
    """
    今の重複の除去（score）との差の検定（test，画像単位の対応のあるブートストラップ）．

    Args:
        results (dict[str, dict]): 条件 → evaluate_variant の戻り値．
        ref (str): 基準の条件．

    Returns:
        pd.DataFrame: 条件ごとの COCO の F値，COCO F80，open F，hF の差と p 値．
    """
    ca = results[ref]["counts"]
    rows = []
    for name, r in results.items():
        if name == ref:
            continue
        cb = r["counts"]
        row = {"name": name}
        row |= {f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco").items()}
        row |= {f"coco80_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco").items()}
        row |= {f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open").items()}
        row |= {f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"]).items()}
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(errors, df, filename="fig_summary.png"):
    """
    （a）test の残した COCO の名前の箱の誤りの種類（1枚あたり）と，（b）重複の除去ごとの test の指標．

    Args:
        errors (pd.DataFrame): run_errors の戻り値．
        df (pd.DataFrame): 条件・分割ごとの指標．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.1, 2]})
    e = errors[errors.split == "test"].pivot(index="error", columns="method", values="per_image").reindex(ERROR_TYPES)
    x = np.arange(len(ERROR_TYPES))
    for j, m in enumerate((PREVIOUS, ADOPTED)):
        axes[0].bar(x + (j - 0.5) * 0.38, e[m], 0.38, label={PREVIOUS: "previous", ADOPTED: "adopted"}[m])
    axes[0].set_xticks(x, ERROR_TYPES, rotation=35, ha="right")
    axes[0].set_ylabel("boxes / image")
    axes[0].set_title("(a) kept COCO-named boxes (test)")
    axes[0].legend(fontsize=8)
    t = df[df.split == "test"].reset_index(drop=True)
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("coco80_precision", "F80 precision"), ("open_f1", "open F"),
            ("sub_hF", "hF"), ("noncoco_name_acc", "non-COCO name"))
    w = 0.8 / len(t)
    for j, (_, r) in enumerate(t.iterrows()):
        axes[1].bar(np.arange(len(cols)) + (j - (len(t) - 1) / 2) * w, [r[c] for c, _ in cols], w, label=r["name"])
    axes[1].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[1].set_ylim(0, 0.65)
    axes[1].set_title("(b) duplicate removal (test)")
    axes[1].legend(fontsize=7, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    E1（誤りの分析）と E2（重複の除去の比較）を行う．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    errors = run_errors(noncoco)
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_errors"), exist_ok=True)
    errors.to_csv(os.path.join(OUTPUT_DIR, "E1_errors", "error_types.csv"), index=False)
    conds = [(r, r, 0.0) for r in BOX_RULES] + [(f"score_area_k{k:g}", "score_area", k) for k in KAPPAS]
    results = {name: evaluate_variant(name, rule, k, fine, noncoco) for name, rule, k in tqdm(conds, desc="重複の除去", leave=False)}
    df = pd.DataFrame([{"name": n, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
                       for n, r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "E2_dedup", "summary.csv"), index=False)
    dev = df[(df.split == "dev") & df.name.str.startswith("score_area")]
    chosen = dev.loc[dev.open_f1.idxmax(), "name"]
    save_json({"chosen_kappa_by_dev_open_f1": chosen}, os.path.join(OUTPUT_DIR, "E2_dedup", "chosen.json"))
    sig = significance(results)
    sig.to_csv(os.path.join(OUTPUT_DIR, "E2_dedup", "paired_bootstrap_test.csv"), index=False)
    print(errors[errors.split == "test"].pivot(index="error", columns="method", values="per_image").reindex(ERROR_TYPES).round(3).to_string(),
          flush=True)
    cols = ["name", "split", "kept_per_image", "f1", "coco80_precision", "coco80_recall", "coco80_f1", "open_f1", "sub_hF",
            "noncoco_recall", "noncoco_name_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print("dev の open F で選んだ κ:", chosen, flush=True)
    print(sig[["name", "coco_f1_diff", "coco_f1_p_value", "coco80_f1_diff", "coco80_f1_p_value", "open_f1_diff", "open_f1_p_value",
               "sub_hF_diff", "sub_hF_p_value"]].round(3).to_string(), flush=True)
    plot_summary(errors, df)


if __name__ == "__main__":
    train()
