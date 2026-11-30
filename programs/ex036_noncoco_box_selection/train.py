"""
ex036：80種類以外の物体の箱の選別の改善（order_071）．学習は行わない．

採用した名前の付け方（report_070）：80種類の名前（式5）は Alpha-CLIP，細かい名前は視覚言語モデル（Qwen2.5-VL-3B，bbox 入力）の答えを
物の意味を優先して語義に対応付けたもの（ex035 の new，τ = 0）．本実験では，OWLv2@50 の全ての箱の細かい名前をこの名前にして，
式6（箱の選別）を変える．

- 視覚言語モデルの量（cached_vlm）：全ての箱について，名前の答え，答えの確からしさ c，「箱の中が1つの物か」の yes の確率 y．
- E1_loss：80種類以外の物体の正解が，全ての箱（OWLv2@50），重複の除去の後，θ の後のどこで失われるか（重複の除去のグループごと）．
- E2_judge：dev で θ を選ぶ．探す組み合わせが多いため2段階で探す．
  - 段階A：重複の除去と θ の組（DEDUP_GROUPS）を，今の物らしさ（adopted）で比べる．
  - 段階B：全ての組（DEDUP_GROUPS）で，物らしさ（BASES × Y_EXPS × C_EXPS × GATES）を比べる（θ の探索が1条件あたり約20秒と速いため，
    全ての組み合わせを探す）．
  θ は dev の open F が最大のもの（open）と，dev の COCO の F値が基準より COCO_TOL 以上下がらない中で open F が最大のもの（coco_keep）の
  2つの基準で選ぶ．
- E3_test：基準（ex035 の提案：採用した式6 と θ，視覚言語モデルの名前），段階A・B の最良を test で比べ，画像単位の対応のある
  ブートストラップ（1000回）で検定する．
"""
import itertools
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, load_instances, load_module, load_records
from model import VLMScorer, dedup_scores, judge_score, yes_question

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_DATA, E20_TRAIN = load_module("ex020")[0], load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E30_DATA = load_module("ex030")[0]
E34_MODEL = load_module("ex034")[1]
E35_MODEL = load_module("ex035")[1]
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
SAVE_EVERY = 25
# 重複の除去のグループと，θ を分ける箱の組（alpha：Alpha-CLIP の細かい名前が COCO のクラスか，vlm：視覚言語モデルの名前が COCO のクラスか）
DEDUP_GROUPS = [("coco_label", "alpha"), ("coco_label", "vlm"), ("alpha_fine", "alpha"), ("vlm", "vlm")]
BASES = ["adopted", "owl"]
Y_EXPS = [0, 1, 2]
C_EXPS = [0, 1]
GATES = [False, True]
N_THETA = 12
COCO_TOL = 0.005
BASELINE = "基準（ex035 の提案）"


# ---------------------------------------------------------------------------
# 視覚言語モデルの量
# ---------------------------------------------------------------------------
def cached_vlm(vlm, coco, records, split):
    """
    全ての箱の視覚言語モデルの答え，確からしさ，yes の確率（SAVE_EVERY 枚ごとに保存し，途中から再開できる）．

    Args:
        vlm (VLMScorer | None): 視覚言語モデル（None ならキャッシュだけを読む）．
        coco (dict): load_coco の戻り値．
        records (list[dict]): 箱ごとの量．
        split (str): 分割．

    Returns:
        dict[int, dict]: 画像ID → {"answers"（長さK），"conf"（K），"yes"（K）}．
    """
    path = os.path.join(DATASET_DIR, f"vlm_{split}.pt")
    out = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    todo = [r for r in records if r["image_id"] not in out]
    if not todo:
        return out
    os.makedirs(DATASET_DIR, exist_ok=True)
    start, n_boxes = time.perf_counter(), 0
    for k, r in enumerate(tqdm(todo, desc=f"VLM {split}", leave=False)):
        out[r["image_id"]] = vlm_one_image(vlm, coco, r)
        n_boxes += len(r["boxes"])
        if (k + 1) % SAVE_EVERY == 0 or k + 1 == len(todo):
            torch.save(out, path)
    print(f"VLM {split}: {(time.perf_counter() - start) / max(n_boxes, 1):.3f} 秒/箱（{n_boxes} 箱）", flush=True)
    return out


def vlm_one_image(vlm, coco, record):
    """
    1枚の写真の全ての箱の視覚言語モデルの量．

    Args:
        vlm (VLMScorer): 視覚言語モデル．
        coco (dict): load_coco の戻り値．
        record (dict): 箱ごとの量．

    Returns:
        dict: "answers"（list[str]），"conf"（np.ndarray，K），"yes"（np.ndarray，K）．
    """
    boxes = np.asarray(record["boxes"]).reshape(-1, 4)
    if len(boxes) == 0:
        return {"answers": [], "conf": np.zeros(0, np.float32), "yes": np.zeros(0, np.float32)}
    image = E19_DATA.load_image(coco, record["image_id"])
    names = [E34_MODEL.make_input(image, b, "bbox") for b in boxes]
    texts, conf = vlm.answer_with_prob([x[0] for x in names], [x[1] for x in names])
    yq = [yes_question(image, b) for b in boxes]
    yes = vlm.yes_prob([x[0] for x in yq], [x[1] for x in yq])
    torch.cuda.empty_cache()  # 画像の大きさが毎回違い，確保したメモリがたまって GPU のメモリからあふれ遅くなったため，1枚ごとに解放する
    return {"answers": texts, "conf": np.array(conf, np.float32), "yes": np.array(yes, np.float32)}


def with_vlm(records, vlm_out):
    """
    箱ごとの量に視覚言語モデルの量を加え，細かい名前を視覚言語モデルの名前（new，τ = 0）にする．

    Args:
        records (list[dict]): 採用した組み合わせの箱ごとの量．
        vlm_out (dict[int, dict]): cached_vlm の戻り値．

    Returns:
        list[dict]: "alpha_sub"・"alpha_coco"（Alpha-CLIP の細かい名前と COCO の名前か），"vlm_syn"・"vlm_coco"・"vlm_conf"・"vlm_yes"，
            "out_sub"（視覚言語モデルの名前）を持つ箱ごとの量．
    """
    coco_syn = frozenset(E20_DATA.class_synsets().values())
    out = []
    for r in records:
        v = vlm_out[r["image_id"]]
        syn = [E35_MODEL.first_object_sense(t) for t in v["answers"]]
        out.append(r | {"alpha_sub": list(r["out_sub"]), "alpha_coco": np.asarray(r["coco_name"], bool), "vlm_syn": syn,
                        "vlm_coco": np.array([E26_MODEL.is_coco_name(s, coco_syn) for s in syn], bool),
                        "vlm_conf": v["conf"], "vlm_yes": v["yes"], "out_sub": list(zip(syn, v["answers"]))})
    return out


def grouped(records, group):
    """
    θ を分ける箱の組（"coco_name"）を選んだ箱ごとの量．

    Args:
        records (list[dict]): with_vlm の戻り値．
        group (str): "alpha" または "vlm"．

    Returns:
        list[dict]: "coco_name" を置き換えた箱ごとの量．
    """
    key = "alpha_coco" if group == "alpha" else "vlm_coco"
    return [r | {"coco_name": r[key]} for r in records]


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------
def noncoco_hits(record, mask, noncoco):
    """
    80種類以外の物体の正解のうち，mask の箱のどれかと IoU 0.5 以上で重なるものの数．

    Args:
        record (dict): 箱ごとの量．
        mask (np.ndarray): 箱を使うか（K，bool）．
        noncoco (dict[int, list[dict]]): noncoco_instances の戻り値．

    Returns:
        tuple[int, int]: 重なる正解の数，正解の数．
    """
    non = noncoco.get(record["image_id"], [])
    if not non or not mask.any():
        return 0, len(non)
    gt = np.array([g["box"] for g in non], np.float32).reshape(-1, 4)
    iou = E26_TRAIN.box_iou(np.asarray(record["boxes"])[mask], gt)
    return int((iou.max(0) >= 0.5).sum()), len(non)


def loss_stages(records, raw, scores, noncoco):
    """
    80種類以外の物体の正解を，全ての箱，重複の除去の後，θ の後で囲めた割合．

    Args:
        records (list[dict]): 箱ごとの量．
        raw (list[np.ndarray]): 重複の除去の後のスコア（除いた箱は −∞）．
        scores (list[np.ndarray]): θ の後のスコア（0 以上を残す）．
        noncoco (dict): noncoco_instances の戻り値．

    Returns:
        dict: "cover_all"，"cover_dedup"，"cover_theta"（囲めた割合），"boxes_dedup"，"boxes_theta"（1枚あたりの箱）．
            （条件の列 "dedup" と名前が重ならないよう "cover_" をつける．初回の実行では "dedup" が条件の列を上書きした）
    """
    c = np.zeros((3, 2))
    for r, x, s in zip(records, raw, scores):
        if r["image_id"] not in noncoco:
            continue
        for j, m in enumerate((np.ones(len(x), bool), np.isfinite(x), s >= 0)):
            c[j] += noncoco_hits(r, m, noncoco)
    return {"cover_all": safe_div(c[0, 0], c[0, 1]), "cover_dedup": safe_div(c[1, 0], c[1, 1]),
            "cover_theta": safe_div(c[2, 0], c[2, 1]),
            "boxes_dedup": float(np.mean([np.isfinite(x).sum() for x in raw])),
            "boxes_theta": float(np.mean([(s >= 0).sum() for s in scores]))}


def raw_scores(records, dedup, base, y_exp, c_exp, gate):
    """
    重複の除去の後の物らしさ（除いた箱は −∞）．

    Args:
        records (list[dict]): 箱ごとの量．
        dedup (str): 重複の除去のグループ．
        base (str): 物らしさの基．
        y_exp (float): y の指数．
        c_exp (float): c の指数．
        gate (bool): 物の意味でない答えの箱を 0 にするか．

    Returns:
        list[np.ndarray]: 画像ごとのスコア．
    """
    return [dedup_scores(r, judge_score(r, base, y_exp, c_exp, gate), dedup) for r in records]


def select_theta(curve, coco_ref):
    """
    dev の θ の探索の結果から，2つの基準で θ を選ぶ．

    Args:
        curve (pd.DataFrame): theta_search の戻り値．
        coco_ref (float | None): coco_keep の基準の COCO の F値（None なら coco_keep は open と同じ）．

    Returns:
        dict[str, dict]: "open"，"coco_keep" → {"theta_coco"，"theta_non"，"dev_coco_f1"，"dev_open_f1"}．
    """
    out = {}
    for crit in ("open", "coco_keep"):
        c = curve if (crit == "open" or coco_ref is None) else curve[curve.coco_f1 >= coco_ref - COCO_TOL]
        c = c if len(c) else curve
        b = c.loc[c.open_f1.idxmax()]
        out[crit] = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non), "dev_coco_f1": float(b.coco_f1),
                     "dev_open_f1": float(b.open_f1)}
    return out


def run_condition(name, cond, recs, noncoco, coco_ref):
    """
    1つの条件の dev の θ の探索と選択（結果があれば読み込む）．

    Args:
        name (str): 条件名．
        cond (dict): "dedup"，"group"，"base"，"y_exp"，"c_exp"，"gate"．
        recs (dict[str, dict[str, list[dict]]]): 組 → 分割 → 箱ごとの量．
        noncoco (dict): 分割 → noncoco_instances の戻り値．
        coco_ref (float | None): coco_keep の基準．

    Returns:
        dict: cond に "theta"（select_theta の戻り値）を加えたもの．
    """
    d = os.path.join(OUTPUT_DIR, "E2_judge", name)
    if os.path.exists(os.path.join(d, "selected.json")):
        return json.load(open(os.path.join(d, "selected.json")))
    os.makedirs(d, exist_ok=True)
    r = recs[cond["group"]]["dev"]
    raw = raw_scores(r, cond["dedup"], cond["base"], cond["y_exp"], cond["c_exp"], cond["gate"])
    curve = E26_TRAIN.theta_search(r, raw, noncoco, "split")
    curve.to_csv(os.path.join(d, "theta_search_dev.csv"), index=False)
    out = cond | {"theta": select_theta(curve, coco_ref)}
    save_json(out, os.path.join(d, "selected.json"))
    return out


def scores_of(records, cond, theta):
    """
    条件と θ での test・dev のスコア．

    Args:
        records (list[dict]): grouped の戻り値．
        cond (dict): 条件．
        theta (dict): "theta_coco"，"theta_non"．

    Returns:
        tuple[list[np.ndarray], list[np.ndarray]]: 重複の除去の後のスコア，θ の後のスコア．
    """
    raw = raw_scores(records, cond["dedup"], cond["base"], cond["y_exp"], cond["c_exp"], cond["gate"])
    return raw, [E26_MODEL.effective_scores(r, x, theta["theta_coco"], theta["theta_non"], "split") for r, x in zip(records, raw)]


def cond_name(c):
    """
    条件名．

    Args:
        c (dict): 条件．

    Returns:
        str: 名前．
    """
    return f"{c['dedup']}_{c['group']}_{c['base']}_y{c['y_exp']}_c{c['c_exp']}_g{int(c['gate'])}"


# ---------------------------------------------------------------------------
# 実験
# ---------------------------------------------------------------------------
def baseline_theta():
    """
    基準（ex035 の提案）の θ（ex030 の採用した組み合わせの θ）．

    Returns:
        dict: "theta_coco"，"theta_non"．
    """
    m = json.load(open(os.path.join(E30_DATA.OUTPUT_DIR, "E2_pipeline", "split_abstain_open_max", "test", str(SEED), "metrics.json")))
    return {"theta_coco": m["theta_coco"], "theta_non": m["theta_non"]}


def run_loss(recs, noncoco, theta0):
    """
    E1_loss：重複の除去のグループごとに，80種類以外の物体の正解を失う段階（今の物らしさと基準の θ）．

    Args:
        recs (dict): 組 → 分割 → 箱ごとの量．
        noncoco (dict): 分割 → noncoco_instances の戻り値．
        theta0 (dict): 基準の θ．

    Returns:
        pd.DataFrame: 表．
    """
    rows = []
    for (dedup, group), split in itertools.product(DEDUP_GROUPS, SPLITS):
        cond = {"dedup": dedup, "group": group, "base": "adopted", "y_exp": 0, "c_exp": 0, "gate": False}
        raw, s = scores_of(recs[group][split], cond, theta0)
        rows.append({"dedup": dedup, "group": group, "split": split, **loss_stages(recs[group][split], raw, s, noncoco[split])})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_loss"), exist_ok=True)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_loss", "summary.csv"), index=False)
    print(df.round(3).to_string(), flush=True)
    return df


def baseline_dev_coco(recs, fine, noncoco, theta0):
    """
    基準の dev の COCO の F値（coco_keep の基準）．

    Args:
        recs (dict): 組 → 分割 → 箱ごとの量．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．
        theta0 (dict): 基準の θ．

    Returns:
        float: COCO の F値．
    """
    cond = {"dedup": "coco_label", "group": "alpha", "base": "adopted", "y_exp": 0, "c_exp": 0, "gate": False}
    _, s = scores_of(recs["alpha"]["dev"], cond, theta0)
    return E26_TRAIN.coco_f1(recs["alpha"]["dev"], s)[0]["f1"]


def run_search(recs, noncoco, coco_ref):
    """
    E2_judge：段階A（重複の除去と θ の組）と段階B（物らしさ）を dev で探す．

    Args:
        recs (dict): 組 → 分割 → 箱ごとの量．
        noncoco (dict): 分割 → noncoco_instances の戻り値．
        coco_ref (float): coco_keep の基準．

    Returns:
        tuple[pd.DataFrame, dict, dict]: 全ての条件の表，段階A の最良，段階B の最良（open と coco_keep の基準ごと）．
    """
    E26_TRAIN.N_THETA = N_THETA
    results = []
    for dedup, group in tqdm(DEDUP_GROUPS, desc="段階A", leave=False):
        c = {"stage": "A", "dedup": dedup, "group": group, "base": "adopted", "y_exp": 0, "c_exp": 0, "gate": False}
        results.append(run_condition(cond_name(c), c, recs, noncoco["dev"], coco_ref))
    best_a = max(results, key=lambda x: x["theta"]["open"]["dev_open_f1"])
    names_a = {cond_name(x) for x in results}
    for (dedup, group), base, y, cx, g in tqdm(list(itertools.product(DEDUP_GROUPS, BASES, Y_EXPS, C_EXPS, GATES)), desc="段階B",
                                               leave=False):
        c = {"stage": "B", "dedup": dedup, "group": group, "base": base, "y_exp": y, "c_exp": cx, "gate": g}
        if cond_name(c) not in names_a:
            results.append(run_condition(cond_name(c), c, recs, noncoco["dev"], coco_ref))
    rows = [{k: v for k, v in x.items() if k != "theta"} | {f"{crit}_{k}": v for crit, t in x["theta"].items() for k, v in t.items()}
            for x in results]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E2_judge", "summary_dev.csv"), index=False)
    print(df.round(4).to_string(), flush=True)
    best_b = {crit: max(results, key=lambda x: x["theta"][crit]["dev_open_f1"]) for crit in ("open", "coco_keep")}
    return df, best_a, best_b


def run_test(recs, fine, noncoco, theta0, best_a, best_b):
    """
    E3_test：基準と段階A・B の最良を test で比べる．

    Args:
        recs (dict): 組 → 分割 → 箱ごとの量．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．
        theta0 (dict): 基準の θ．
        best_a (dict): 段階A の最良．
        best_b (dict): 基準 → 段階B の最良．

    Returns:
        pd.DataFrame: 表．
    """
    base = {"dedup": "coco_label", "group": "alpha", "base": "adopted", "y_exp": 0, "c_exp": 0, "gate": False}
    conds = [(BASELINE, base, theta0), ("段階A の最良（open）", best_a, best_a["theta"]["open"]),
             ("段階B の最良（open）", best_b["open"], best_b["open"]["theta"]["open"]),
             ("段階B の最良（coco_keep）", best_b["coco_keep"], best_b["coco_keep"]["theta"]["coco_keep"])]
    rows, counts = [], {}
    for (name, c, th), split in itertools.product(conds, SPLITS):
        r = recs[c["group"]][split]
        raw, s = scores_of(r, c, th)
        m, cnt = E26_TRAIN.test_metrics(r, s, fine[split], noncoco[split])
        rows.append({"method": name, "split": split, "condition": cond_name(c), **th, **m, **loss_stages(r, raw, s, noncoco[split])})
        if split == "test":
            counts[name] = cnt
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(OUTPUT_DIR, "E3_test"), exist_ok=True)
    df.to_csv(os.path.join(OUTPUT_DIR, "E3_test", "summary.csv"), index=False)
    sig = []
    for name in [c[0] for c in conds[1:]]:
        ca, cb = counts[BASELINE], counts[name]
        sig.append({"a": BASELINE, "b": name,
                    **{f"coco_f1_{k}": x for k, x in E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco").items()},
                    **{f"open_f1_{k}": x for k, x in E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open").items()},
                    **{f"sub_hF_{k}": x for k, x in E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"]).items()}})
    pd.DataFrame(sig).to_csv(os.path.join(OUTPUT_DIR, "E3_test", "paired_bootstrap_test.csv"), index=False)
    cols = ["method", "split", "condition", "kept_per_image", "precision", "recall", "f1", "open_precision", "open_recall_noncoco",
            "open_f1", "sub_hF", "noncoco_recall", "noncoco_name_acc", "cover_all", "cover_dedup", "cover_theta"]
    print(df[[c for c in cols if c in df]].round(3).to_string(), flush=True)
    print(pd.DataFrame(sig)[["b", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff",
                             "sub_hF_p_value"]].round(3).to_string(), flush=True)
    return df


def plot_loss(loss, test, filename="fig_loss.png"):
    """
    80種類以外の物体の正解を囲めた割合を，段階（全ての箱，重複の除去の後，θ の後）ごとに描く（test）．

    Args:
        loss (pd.DataFrame): run_loss の戻り値．
        test (pd.DataFrame): run_test の戻り値．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    t = loss[loss.split == "test"]
    x = np.arange(3)
    for k, (_, r) in enumerate(t.iterrows()):
        axes[0].bar(x + (k - 1.5) * 0.2, [r["cover_all"], r["cover_dedup"], r["cover_theta"]], 0.2, label=f"{r['dedup']} / {r['group']}")
    axes[0].set_xticks(x, ["all boxes", "after dedup", "after θ"])
    axes[0].set_ylabel("non-COCO GT covered (IoU≥0.5)")
    axes[0].set_title("(a) where non-COCO objects are lost (test)")
    axes[0].legend(fontsize=8)
    tt = test[test.split == "test"].reset_index(drop=True)
    labels = ["baseline", "best A", "best B (open)", "best B (coco_keep)"][:len(tt)]
    w = 0.25
    for j, (col, name) in enumerate((("f1", "COCO F"), ("open_f1", "open F"), ("noncoco_recall", "non-COCO covered"))):
        axes[1].bar(np.arange(len(tt)) + (j - 1) * w, tt[col], w, label=name)
    axes[1].set_xticks(np.arange(len(tt)), labels, rotation=15)
    axes[1].set_title("(b) pipeline (test)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    視覚言語モデルの量を求め，E1〜E3 を実行する．
    """
    E17_MODEL.set_seed(SEED)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    records = {sp: load_records(sp) for sp in SPLITS}
    paths = [os.path.join(DATASET_DIR, f"vlm_{sp}.pt") for sp in SPLITS]
    done = all(os.path.exists(p) and len(torch.load(p, weights_only=False)) == len(records[sp]) for p, sp in zip(paths, SPLITS))
    vlm = None if done else VLMScorer()
    vlm_out = {sp: cached_vlm(vlm, coco, records[sp], sp) for sp in SPLITS}
    del vlm
    torch.cuda.empty_cache()
    full = {sp: with_vlm(records[sp], vlm_out[sp]) for sp in SPLITS}
    recs = {g: {sp: grouped(full[sp], g) for sp in SPLITS} for g in ("alpha", "vlm")}
    theta0 = baseline_theta()
    loss = run_loss(recs, noncoco, theta0)
    coco_ref = baseline_dev_coco(recs, fine, noncoco, theta0)
    _, best_a, best_b = run_search(recs, noncoco, coco_ref)
    save_json({"baseline_theta": theta0, "baseline_dev_coco_f1": coco_ref, "best_a": best_a, "best_b": best_b},
              os.path.join(OUTPUT_DIR, "E2_judge", "selected.json"))
    test = run_test(recs, fine, noncoco, theta0, best_a, best_b)
    plot_loss(loss, test)


if __name__ == "__main__":
    train()
