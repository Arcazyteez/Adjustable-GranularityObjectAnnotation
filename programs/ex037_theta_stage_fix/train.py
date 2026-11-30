"""
ex037：θ の段階で80種類以外の物体の箱が捨てられる原因の分析と修正（order_072）．学習は行わない．

対象は ex036（report_071）の段階B の最良（重複の除去と θ の組は視覚言語モデルの名前，物らしさは o²·m_coco·m_fine·m_nonother·y·c）．
視覚言語モデルの量は ex036 のキャッシュを使う（新たに求めない）．

- E1_diagnosis：重複の除去の後に残った箱を，正解との関係で分類する（80種類以外の正解に名前も正しく当たる，当たるが名前が違う，
  COCO の正解に当たる，正解に当たらず LVIS で確かめられる，正解に当たらず確かめられない）．θ の前後の数と，各量（o，m_coco，m_fine，
  m_nonother，y，c，スコア）で「名前も正しく当たる箱」と「その他の箱」を分ける AUC を箱の組ごとに求める．確かめられない箱の見本の図も作る．
- E2_search：dev で θ を選ぶ．
  - 段階A：80種類の名前の対応付けの修正（fix）の有無を，ex036 の最良の物らしさで比べる．
  - 段階B：fix ありで，80種類以外の名前の箱の物らしさ o^a·m_coco^b·(m_fine·m_nonother)^g·y^e·c^f を探す（NON_GRID）．
  θ は3つの基準で選ぶ：strict（dev の open F（今の数え方）が最大），keep（COCO の F値を基準から COCO_TOL 以上下げない中で
  open F が最大），lvis（同じ制約の中で LVIS の数え方の open F が最大），keep80（80種類の名前の箱だけで数えた COCO の F値
  （COCO F80）を ex036 の最良から COCO_TOL 以上下げない中で open F が最大）．
- E3_test：基準（ex035 の提案），ex036 の最良，修正を順に加えたものを test で比べ，画像単位の対応のあるブートストラップ（1000回）で検定する．
"""
import itertools
import json
import multiprocessing as mp
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import rankdata
from tqdm import tqdm

from data import OUTPUT_DIR, load_instances, load_module, load_records, load_vlm, lvis_verified
from model import COCO_EXPONENTS, answer_synset, compatible, group_score, open_counts_both, verifiable

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_DATA, E20_TRAIN = load_module("ex020")[0], load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E36_MODEL, E36_TRAIN = load_module("ex036")[1], load_module("ex036")[2]
E36_OUTPUT = load_module("ex036")[0].OUTPUT_DIR
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
N_THETA = 12
N_PROC = 1  # θ の探索の並列数．4 で fork の並列にしたところ，子のプロセスが CPU を使わずに止まった（PyTorch などのスレッドを持つ親を fork したためと考えられる）ため1にする（1条件約20秒，全体約16分）
COCO_TOL = 0.005
FACTORS = ["o", "m_coco", "m_fine", "m_nonother", "y", "c", "score"]
# 80種類以外の名前の箱の物らしさの指数 (a, b, g, e, f)：o^a·m_coco^b·(m_fine·m_nonother)^g·y^e·c^f
NON_GRID = list(itertools.product([1, 2], [0, 1], [0, 1], [0, 1], [0, 1, 2]))
CRITERIA = ["strict", "keep", "lvis", "keep80"]
N_EXAMPLES = 48
BASELINE, EX036 = "基準（ex035 の提案）", "ex036 の最良"
E26_TRAIN.N_THETA = N_THETA
_SHARED = {}  # 並列の子のプロセスに渡す dev の量（fork で共有する）


# ---------------------------------------------------------------------------
# 箱ごとの量
# ---------------------------------------------------------------------------
def with_vlm(records, vlm_out, fix, verified):
    """
    箱ごとの量に視覚言語モデルの量を加え，細かい名前と θ・重複の除去の組を視覚言語モデルの名前にする．

    Args:
        records (list[dict]): 採用した組み合わせの箱ごとの量．
        vlm_out (dict[int, dict]): data の load_vlm の戻り値．
        fix (bool): 80種類の名前の対応付けを直すか．
        verified (dict[int, frozenset[str]]): data の lvis_verified の戻り値．

    Returns:
        list[dict]: "vlm_syn"・"vlm_coco"・"vlm_conf"・"vlm_yes"，"out_sub"（視覚言語モデルの名前），"coco_name"（= vlm_coco），
            "verif"（正解に当たらないとき誤りに数えるか）を持つ箱ごとの量．
    """
    coco_syn = frozenset(E20_DATA.class_synsets().values())
    out = []
    for r in records:
        v = vlm_out[r["image_id"]]
        syn = [answer_synset(t, fix) for t in v["answers"]]
        is_coco = np.array([E26_MODEL.is_coco_name(s, coco_syn) for s in syn], bool)
        q = r | {"alpha_sub": list(r["out_sub"]), "alpha_coco": np.asarray(r["coco_name"], bool), "vlm_syn": syn, "vlm_coco": is_coco,
                 "vlm_conf": v["conf"], "vlm_yes": v["yes"], "out_sub": list(zip(syn, v["answers"])), "coco_name": is_coco}
        out.append(add_verif(q, verified))
    return out


def add_verif(record, verified):
    """
    正解に当たらない箱を誤りに数えるか（"verif"）を加える．COCO の名前の箱は常に数え，80種類以外の名前の箱は
    名前に合うカテゴリがその画像で確認済みのときだけ数える．

    Args:
        record (dict): 箱ごとの量（"coco_name"，"out_sub"）．
        verified (dict[int, frozenset[str]]): data の lvis_verified の戻り値．

    Returns:
        dict: "verif"（K，bool）を加えた箱ごとの量．
    """
    ver = verified.get(record["image_id"], frozenset())
    v = [bool(c) or verifiable(s[0], ver) for c, s in zip(record["coco_name"], record["out_sub"])]
    return record | {"verif": np.array(v, bool)}


def baseline_records(records, vlm_out, verified):
    """
    基準（ex035 の提案）の箱ごとの量（θ の組は Alpha-CLIP の細かい名前が COCO のクラスか，細かい名前は視覚言語モデルの名前）．

    Args:
        records (list[dict]): 採用した組み合わせの箱ごとの量．
        vlm_out (dict[int, dict]): load_vlm の戻り値．
        verified (dict): lvis_verified の戻り値．

    Returns:
        list[dict]: 箱ごとの量．
    """
    return [add_verif(r, verified) for r in E36_TRAIN.grouped(E36_TRAIN.with_vlm(records, vlm_out), "alpha")]


def raw_scores(records, method):
    """
    重複の除去の後の物らしさ（除いた箱は −∞）．

    Args:
        records (list[dict]): 箱ごとの量．
        method (dict): "kind"（"baseline" または "group"），"non"（80種類以外の名前の箱の指数 (a, b, g, d, e, f)）．

    Returns:
        list[np.ndarray]: 画像ごとのスコア．
    """
    if method["kind"] == "baseline":
        return [E36_MODEL.dedup_scores(r, E36_MODEL.judge_score(r, "adopted", 0, 0, False), "coco_label") for r in records]
    return [E36_MODEL.dedup_scores(r, group_score(r, tuple(method["non"])), "vlm") for r in records]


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


def non_exponents(a, b, g, e, f):
    """
    NON_GRID の組を，group_score の指数 (a, b, g, d, e, f) にする（m_fine と m_nonother は同じ指数）．

    Args:
        a, b, g, e, f (int): o，m_coco，m_fine・m_nonother，y，c の指数．

    Returns:
        list[int]: 指数．
    """
    return [a, b, g, g, e, f]


# ---------------------------------------------------------------------------
# E1：分析
# ---------------------------------------------------------------------------
def box_class(record, k, iou_n, iou_c, non):
    """
    重複の除去の後に残った1つの箱の，正解との関係．

    Args:
        record (dict): 箱ごとの量．
        k (int): 箱の番号．
        iou_n (np.ndarray): 80種類以外の正解との IoU（K×G_n）．
        iou_c (np.ndarray): COCO の正解との IoU（K×G_c）．
        non (list[dict]): 80種類以外の正解．

    Returns:
        str: "tp_non"（80種類以外の正解に名前も正しく当たる），"non_wrongname"，"on_coco_gt"，"fp_verified"，"fp_unverified"．
    """
    pred = record["out_sub"][k][0]
    hit = np.where(iou_n[k] >= 0.5)[0]
    if any(pred and compatible(pred, non[g]["synset"]) for g in hit):
        return "tp_non"
    if len(hit):
        return "non_wrongname"
    if (iou_c[k] >= 0.5).any():
        return "on_coco_gt"
    return "fp_verified" if record["verif"][k] else "fp_unverified"


def classify_boxes(records, raw, scores, noncoco):
    """
    重複の除去の後に残った箱の分類と量（LVIS の注釈がある画像のみ）．

    Args:
        records (list[dict]): 箱ごとの量．
        raw (list[np.ndarray]): 重複の除去の後のスコア．
        scores (list[np.ndarray]): θ の後のスコア．
        noncoco (dict): noncoco_instances の戻り値．

    Returns:
        pd.DataFrame: 箱ごとの "image_id"，"k"，"group"（coco/non），"cls"，"kept"，FACTORS，"answer"．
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
            rows.append({"image_id": r["image_id"], "k": int(k), "group": "coco" if r["coco_name"][k] else "non",
                         "cls": box_class(r, k, iou_n, iou_c, non), "kept": bool(s[k] >= 0), "o": r["det_scores"][k],
                         "m_coco": r["coco_mass"][k], "m_fine": r["fine_mass"][k], "m_nonother": r["nonother"][k],
                         "y": r["vlm_yes"][k], "c": r["vlm_conf"][k], "score": x[k], "answer": r["out_sub"][k][1]})
    return pd.DataFrame(rows)


def auc(labels, values):
    """
    AUC（順位による．正例の値が大きいほど 1 に近い）．

    Args:
        labels (np.ndarray): 正例か（N，bool）．
        values (np.ndarray): 値（N）．

    Returns:
        float: AUC（正例か負例が無ければ NaN）．
    """
    labels = np.asarray(labels, bool)
    p, q = labels.sum(), (~labels).sum()
    if not p or not q:
        return float("nan")
    r = rankdata(values)
    return float((r[labels].sum() - p * (p + 1) / 2) / (p * q))


def factor_auc(boxes):
    """
    箱の組ごとに，各量で正しい箱（COCO の名前の箱は COCO の正解に当たる箱，80種類以外の名前の箱は tp_non）とその他を分ける AUC．

    Args:
        boxes (pd.DataFrame): classify_boxes の戻り値．

    Returns:
        pd.DataFrame: "group"，"negatives"（負例の種類），FACTORS の AUC．
    """
    rows = []
    for group, positive in (("coco", "on_coco_gt"), ("non", "tp_non")):
        b = boxes[boxes.group == group]
        for neg_name, neg in (("verified_errors", ["fp_verified", "non_wrongname", "on_coco_gt", "tp_non"]),
                              ("unverified", ["fp_unverified"]), ("all", None)):
            neg = [c for c in (neg or b.cls.unique()) if c != positive]
            s = b[b.cls.isin([positive] + neg)]
            rows.append({"group": group, "negatives": neg_name, "n_pos": int((s.cls == positive).sum()), "n_neg": int((s.cls != positive).sum()),
                         **{f: auc(s.cls == positive, s[f]) for f in FACTORS}})
    return pd.DataFrame(rows)


def class_table(boxes):
    """
    箱の組と分類ごとの，重複の除去の後と θ の後の箱の数．

    Args:
        boxes (pd.DataFrame): classify_boxes の戻り値．

    Returns:
        pd.DataFrame: "group"，"cls"，"after_dedup"，"after_theta"．
    """
    g = boxes.groupby(["group", "cls"])
    return pd.DataFrame({"after_dedup": g.size(), "after_theta": g.kept.sum()}).reset_index()


def plot_unverified_examples(boxes, records, coco, filename):
    """
    θ で捨てられ，LVIS で確かめられない80種類以外の名前の箱（o·c の上位30%）の見本を描く．

    Args:
        boxes (pd.DataFrame): classify_boxes の戻り値（dev）．
        records (list[dict]): 箱ごとの量（dev）．
        coco (dict): load_coco の戻り値．
        filename (str): 保存先．
    """
    n = boxes[(boxes.group == "non") & (~boxes.kept)].copy()
    n["oc"] = n.o * n.c
    pool = n[(n.cls == "fp_unverified") & (n.oc >= n.oc.quantile(0.7))].sample(N_EXAMPLES, random_state=SEED)
    pool.to_csv(filename.replace(".png", ".csv"), index=False)
    rec = {r["image_id"]: r for r in records}
    canvas = Image.new("RGB", (8 * 220, (N_EXAMPLES // 8) * 250), "white")
    draw = ImageDraw.Draw(canvas)
    for j, (_, row) in enumerate(pool.iterrows()):
        img = E19_DATA.load_image(coco, row.image_id).convert("RGB")
        x0, y0, x1, y1 = np.asarray(rec[row.image_id]["boxes"])[row.k]
        w, h = x1 - x0, y1 - y0
        ImageDraw.Draw(img).rectangle([x0, y0, x1, y1], outline="red", width=3)
        crop = img.crop((max(0, x0 - 0.4 * w - 10), max(0, y0 - 0.4 * h - 10), min(img.width, x1 + 0.4 * w + 10),
                         min(img.height, y1 + 0.4 * h + 10)))
        crop.thumbnail((210, 210))
        cx, cy = (j % 8) * 220, (j // 8) * 250
        canvas.paste(crop, (cx + 5, cy + 5))
        draw.text((cx + 5, cy + 222), f"{j}: {row.answer}", fill="black")
    canvas.save(filename)


def run_diagnosis(recs, noncoco, theta36, coco):
    """
    E1_diagnosis：ex036 の最良の箱の分類，AUC，確かめられない箱の見本．

    Args:
        recs (dict): 名前 → 分割 → 箱ごとの量．
        noncoco (dict): 分割 → noncoco_instances．
        theta36 (dict): ex036 の最良の θ．
        coco (dict): load_coco の戻り値．

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 分類の表，AUC の表（dev・test）．
    """
    d = os.path.join(OUTPUT_DIR, "E1_diagnosis")
    os.makedirs(d, exist_ok=True)
    method = {"kind": "group", "non": list(COCO_EXPONENTS)}
    tables, aucs = [], []
    for split in SPLITS:
        r = recs["nofix"][split]
        raw = raw_scores(r, method)
        b = classify_boxes(r, raw, theta_scores(r, raw, theta36), noncoco[split])
        tables.append(class_table(b).assign(split=split))
        aucs.append(factor_auc(b).assign(split=split))
        if split == "dev":
            plot_unverified_examples(b, r, coco, os.path.join(d, "fig_unverified_examples.png"))
    table, auc_df = pd.concat(tables), pd.concat(aucs)
    table.to_csv(os.path.join(d, "box_classes.csv"), index=False)
    auc_df.to_csv(os.path.join(d, "factor_auc.csv"), index=False)
    print(table.to_string(), flush=True)
    print(auc_df.round(3).to_string(), flush=True)
    return table, auc_df


# ---------------------------------------------------------------------------
# E2：θ の探索
# ---------------------------------------------------------------------------
def prefixed(metrics, prefix):
    """
    指標の名前に接頭辞をつける．

    Args:
        metrics (dict): 指標．
        prefix (str): 接頭辞．

    Returns:
        dict: 接頭辞をつけた指標．
    """
    return {f"{prefix}{k}": v for k, v in metrics.items()}


def coco80_scores(records, scores):
    """
    80種類の名前の箱だけを残したスコア（COCO F80 用．80種類以外の名前の箱は −∞）．
    COCO の F値は残した全ての箱を80種類のラベルの予測として数えるため，80種類以外の名前の箱を残すと必ず誤りが増える．
    COCO F80 は，80種類以外の名前の箱を「80種類のどれでもない」という出力とみなし，COCO の評価から除く．

    Args:
        records (list[dict]): 箱ごとの量（"coco_name"）．
        scores (list[np.ndarray]): θ の後のスコア．

    Returns:
        list[np.ndarray]: スコア．
    """
    return [np.where(np.asarray(r["coco_name"], bool), x, -np.inf) for r, x in zip(records, scores)]


def theta_curve(records, raw, noncoco):
    """
    dev で θ の候補の全ての組について COCO の F値，COCO F80，2つの数え方の open F を求める．

    Args:
        records (list[dict]): 箱ごとの量（dev）．
        raw (list[np.ndarray]): raw_scores の戻り値．
        noncoco (dict): dev の noncoco_instances．

    Returns:
        pd.DataFrame: "theta_coco"，"theta_non"，"coco_f1"，"coco80_f1"，"open_*"（strict），"lvis_open_*"（lvis）．
    """
    cand = E26_TRAIN.theta_candidates(records, raw, "split")
    rows = []
    for tc, tn in itertools.product(cand["coco"], cand["non"]):
        s = theta_scores(records, raw, {"theta_coco": tc, "theta_non": tn})
        strict, lvis = open_counts_both(records, s, noncoco)
        rows.append({"theta_coco": tc, "theta_non": tn, "coco_f1": E26_TRAIN.coco_f1(records, s)[0]["f1"],
                     "coco80_f1": E26_TRAIN.coco_f1(records, coco80_scores(records, s))[0]["f1"], **E26_TRAIN.open_metrics(strict), **prefixed(E26_TRAIN.open_metrics(lvis), "lvis_")})
    return pd.DataFrame(rows)


def select_theta(curve, coco_ref, coco80_ref):
    """
    4つの基準で θ を選ぶ．
    - strict：今の数え方の open F が最大（ex036 と同じ）．
    - keep：dev の COCO の F値が基準（ex035 の提案）より COCO_TOL 以上下がらない中で，今の数え方の open F が最大．
    - lvis：dev の COCO の F値が基準（ex035 の提案）より COCO_TOL 以上下がらない中で，LVIS の数え方の open F が最大．
      （制約が無いと，確かめられない箱は誤りに数えないため，80種類以外の名前の箱を全て残す θ が選ばれ，COCO の F値が 0.15 まで下がった）
    - keep80：dev の COCO F80 が ex036 の最良より COCO_TOL 以上下がらない中で，今の数え方の open F が最大．

    Args:
        curve (pd.DataFrame): theta_curve の戻り値．
        coco_ref (float): 基準の dev の COCO の F値．
        coco80_ref (float): ex036 の最良の dev の COCO F80．

    Returns:
        dict[str, dict]: 基準 → {"theta_coco"，"theta_non"，"dev_coco_f1"，"dev_coco80_f1"，"dev_open_f1"，"dev_lvis_open_f1"}．
    """
    out = {}
    for crit, col in (("strict", "open_f1"), ("keep", "open_f1"), ("lvis", "lvis_open_f1"), ("keep80", "open_f1")):
        c = {"strict": curve, "keep80": curve[curve.coco80_f1 >= coco80_ref - COCO_TOL]}.get(crit, curve[curve.coco_f1 >= coco_ref - COCO_TOL])
        b = (c if len(c) else curve).loc[(c if len(c) else curve)[col].idxmax()]
        out[crit] = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non), "dev_coco_f1": float(b.coco_f1),
                     "dev_coco80_f1": float(b.coco80_f1), "dev_open_f1": float(b.open_f1), "dev_lvis_open_f1": float(b.lvis_open_f1)}
    return out


def cond_name(cond):
    """
    条件名．

    Args:
        cond (dict): "fix"，"non"．

    Returns:
        str: 名前（例：fix1_o2_mc1_mf1_mn1_y1_c1）．
    """
    a, b, g, d, e, f = cond["non"]
    return f"fix{int(cond['fix'])}_o{a}_mc{b}_mf{g}_mn{d}_y{e}_c{f}"


def run_condition(cond):
    """
    1つの条件の dev の θ の探索と選択（結果があれば読み込む）．dev の量は _SHARED から読む．

    Args:
        cond (dict): "stage"，"fix"，"kind"，"non"．

    Returns:
        dict: cond に "theta"（select_theta の戻り値）を加えたもの．
    """
    d = os.path.join(OUTPUT_DIR, "E2_search", cond_name(cond))
    csv = os.path.join(d, "theta_search_dev.csv")
    curve = pd.read_csv(csv) if os.path.exists(csv) else None  # 表があれば θ の選択だけをやり直す
    if curve is None or "coco80_f1" not in curve:
        os.makedirs(d, exist_ok=True)
        r = _SHARED["recs"]["fix" if cond["fix"] else "nofix"]["dev"]
        curve = theta_curve(r, raw_scores(r, cond), _SHARED["noncoco"])
        curve.to_csv(csv, index=False)
    out = cond | {"theta": select_theta(curve, _SHARED["coco_ref"], _SHARED["coco80_ref"])}
    save_json(out, os.path.join(d, "selected.json"))
    return out


def run_search(recs, noncoco, coco_ref, coco80_ref):
    """
    E2_search：段階A（fix の有無）と段階B（80種類以外の名前の箱の物らしさ）を dev で探す（N_PROC 個のプロセスで並列）．

    Args:
        recs (dict): 名前 → 分割 → 箱ごとの量．
        noncoco (dict): 分割 → noncoco_instances．
        coco_ref (float): 基準の dev の COCO の F値（keep と lvis の基準の制約）．
        coco80_ref (float): ex036 の最良の dev の COCO F80（keep80 の基準の制約）．

    Returns:
        tuple[pd.DataFrame, list[dict]]: 全ての条件の表，全ての条件の結果．
    """
    conds = [{"stage": "A", "fix": fix, "kind": "group", "non": list(COCO_EXPONENTS)} for fix in (False, True)]
    names = {cond_name(c) for c in conds}
    conds += [c for c in ({"stage": "B", "fix": True, "kind": "group", "non": non_exponents(*g)} for g in NON_GRID)
              if cond_name(c) not in names]
    _SHARED.update(recs=recs, noncoco=noncoco["dev"], coco_ref=coco_ref, coco80_ref=coco80_ref)
    if N_PROC > 1:
        with mp.get_context("fork").Pool(N_PROC) as pool:
            results = list(tqdm(pool.imap(run_condition, conds), total=len(conds), desc="θ の探索", leave=False))
    else:
        results = [run_condition(c) for c in tqdm(conds, desc="θ の探索", leave=False)]
    rows = [{k: (cond_name(x) if k == "non" else v) for k, v in x.items() if k != "theta"}
            | {f"{crit}_{k}": v for crit, t in x["theta"].items() for k, v in t.items()} for x in results]
    df = pd.DataFrame(rows).rename(columns={"non": "condition"})
    df.to_csv(os.path.join(OUTPUT_DIR, "E2_search", "summary_dev.csv"), index=False)
    print(df.round(4).to_string(), flush=True)
    return df, results


# ---------------------------------------------------------------------------
# E3：test
# ---------------------------------------------------------------------------
def best_fixed(results, crit):
    """
    80種類の名前の修正をした条件（fix）の中で，基準の dev の open F が最大の条件．
    （初回の実行では fix の無い条件も含めて選び，fix の無い条件を fix の箱ごとの量で評価してしまったため，fix の条件に限る）

    Args:
        results (list[dict]): run_search の結果．
        crit (str): "strict"，"keep"，"lvis"，"keep80"．

    Returns:
        dict: 条件．
    """
    key = "dev_lvis_open_f1" if crit == "lvis" else "dev_open_f1"
    return max([x for x in results if x["fix"]], key=lambda x: x["theta"][crit][key])


def test_methods(results, theta0, theta36):
    """
    test で比べる手法．

    Args:
        results (list[dict]): run_search の結果．
        theta0 (dict): 基準の θ．
        theta36 (dict): ex036 の最良の θ（ex036 で選んだもの）．

    Returns:
        list[tuple[str, str, dict, dict]]: (手法名, 箱ごとの量の名前, 条件, θ)．
    """
    a = {x["fix"]: x for x in results if x["stage"] == "A"}
    b = {crit: best_fixed(results, crit) for crit in CRITERIA}
    return [(BASELINE, "baseline", {"kind": "baseline"}, theta0),
            (EX036, "nofix", a[False], theta36),
            ("＋80種類の名前の修正", "fix", a[True], a[True]["theta"]["strict"]),
            ("＋組ごとの物らしさ", "fix", b["strict"], b["strict"]["theta"]["strict"]),
            ("＋組ごとの物らしさ（θ は keep）", "fix", b["keep"], b["keep"]["theta"]["keep"]),
            ("＋組ごとの物らしさ（θ は lvis）", "fix", b["lvis"], b["lvis"]["theta"]["lvis"]),
            ("＋組ごとの物らしさ（θ は keep80）", "fix", b["keep80"], b["keep80"]["theta"]["keep80"])]


def evaluate(records, method, theta, fine, noncoco):
    """
    1つの手法の全ての指標と，ブートストラップ用の計数．

    Args:
        records (list[dict]): 箱ごとの量．
        method (dict): 条件．
        theta (dict): θ．
        fine (dict): fine_instances．
        noncoco (dict): noncoco_instances．

    Returns:
        tuple[dict, dict]: 指標，計数（"coco"，"coco80"，"sub"，"open"，"lvis"）．
    """
    raw = raw_scores(records, method)
    s = theta_scores(records, raw, theta)
    m, cnt = E26_TRAIN.test_metrics(records, s, fine, noncoco)
    _, lvis = open_counts_both(records, s, noncoco)
    m80, c80 = E26_TRAIN.coco_f1(records, coco80_scores(records, s))
    non_kept = float(np.mean([((x >= 0) & ~np.asarray(r["coco_name"], bool)).sum() for r, x in zip(records, s)]))
    out = m | prefixed({k: m80[k] for k in ("precision", "recall", "f1")}, "coco80_") | prefixed(E26_TRAIN.open_metrics(lvis), "lvis_") | E36_TRAIN.loss_stages(records, raw, s, noncoco) | {"non_kept_per_image": non_kept}
    return out, cnt | {"lvis": lvis, "coco80": c80}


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
    return {"a": a, "b": b, **prefixed(E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco"), "coco_f1_"),
            **prefixed(E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco"), "coco80_f1_"),
            **prefixed(E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open"), "open_f1_"),
            **prefixed(E26_TRAIN.paired_bootstrap_f(ca["lvis"], cb["lvis"], "open"), "lvis_open_f1_"),
            **prefixed(E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"]), "sub_hF_")}


def run_test(recs, fine, noncoco, methods):
    """
    E3_test：手法を dev と test で評価し，test で基準と ex036 の最良に対する差を検定する．

    Args:
        recs (dict): 名前 → 分割 → 箱ごとの量．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．
        methods (list[tuple]): test_methods の戻り値．

    Returns:
        pd.DataFrame: 表．
    """
    rows, counts = [], {}
    for (name, rec, cond, th), split in tqdm(list(itertools.product(methods, SPLITS)), desc="test", leave=False):
        m, cnt = evaluate(recs[rec][split], cond, th, fine[split], noncoco[split])
        rows.append({"method": name, "split": split, "condition": cond_name(cond) if cond["kind"] == "group" else "baseline", **th, **m})
        if split == "test":
            counts[name] = cnt
    df = pd.DataFrame(rows)
    d = os.path.join(OUTPUT_DIR, "E3_test")
    os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, "summary.csv"), index=False)
    sig = pd.DataFrame([significance(counts, a, m[0]) for a in (BASELINE, EX036) for m in methods if m[0] != a
                        and not (a == EX036 and m[0] == BASELINE)])
    sig.to_csv(os.path.join(d, "paired_bootstrap_test.csv"), index=False)
    cols = ["method", "split", "kept_per_image", "non_kept_per_image", "f1", "coco80_f1", "open_f1", "lvis_open_f1", "lvis_open_precision", "sub_hF",
            "noncoco_recall", "noncoco_name_acc", "cover_dedup", "cover_theta"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["a", "b", "coco_f1_diff", "coco_f1_p_value", "coco80_f1_diff", "coco80_f1_p_value", "open_f1_diff", "open_f1_p_value", "lvis_open_f1_diff", "lvis_open_f1_p_value",
               "sub_hF_diff", "sub_hF_p_value"]].round(3).to_string(), flush=True)
    return df


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def plot_diagnosis(table, auc_df, filename="fig_diagnosis.png"):
    """
    (a) 80種類以外の名前の箱の分類ごとの数（重複の除去の後と θ の後，dev），(b) 各量の AUC（80種類以外の名前の箱，全ての負例，dev）．

    Args:
        table (pd.DataFrame): run_diagnosis の分類の表．
        auc_df (pd.DataFrame): run_diagnosis の AUC の表．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    t = table[(table.split == "dev") & (table.group == "non")].set_index("cls")
    order = [c for c in ("tp_non", "non_wrongname", "on_coco_gt", "fp_verified", "fp_unverified") if c in t.index]
    x = np.arange(len(order))
    axes[0].bar(x - 0.2, t.loc[order, "after_dedup"], 0.4, label="after dedup")
    axes[0].bar(x + 0.2, t.loc[order, "after_theta"], 0.4, label="after θ")
    axes[0].set_xticks(x, order, rotation=20)
    axes[0].set_ylabel("boxes (dev)")
    axes[0].set_title("(a) non-COCO-named boxes by relation to GT")
    axes[0].legend()
    for k, group in enumerate(("coco", "non")):
        a = auc_df[(auc_df.split == "dev") & (auc_df.group == group) & (auc_df.negatives == "all")].iloc[0]
        axes[1].bar(np.arange(len(FACTORS)) + (k - 0.5) * 0.4, [a[f] for f in FACTORS], 0.4, label=f"{group}-named boxes")
    axes[1].axhline(0.5, color="gray", lw=0.8, ls="--")
    axes[1].set_xticks(np.arange(len(FACTORS)), FACTORS, rotation=20)
    axes[1].set_ylim(0.3, 1.0)
    axes[1].set_ylabel("AUC (correct vs other boxes)")
    axes[1].set_title("(b) how well each factor separates correct boxes (dev)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def plot_summary(test, filename="fig_summary.png"):
    """
    test の手法ごとの指標（COCO の F値，open F の2つの数え方，80種類以外の物体を囲めた割合と名前も正しい割合）．

    Args:
        test (pd.DataFrame): run_test の戻り値．
        filename (str): 保存するファイル名．
    """
    t = test[test.split == "test"].reset_index(drop=True)
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F (strict)"), ("lvis_open_f1", "open F (LVIS rule)"),
            ("noncoco_recall", "non-COCO covered"), ("noncoco_name_acc", "non-COCO name correct"))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.8 / len(t)
    for j, (_, r) in enumerate(t.iterrows()):
        ax.bar(np.arange(len(cols)) + (j - (len(t) - 1) / 2) * w, [r[c] for c, _ in cols], w, label=f"M{j + 1}")
    ax.set_xticks(np.arange(len(cols)), [n for _, n in cols])
    ax.set_title("test: M1 baseline, M2 ex036 best, M3 +COCO-name fix, M4 +group score, M5 COCO-keep θ, M6 LVIS-rule θ, M7 COCO-F80-keep θ",
                 fontsize=8)
    ax.legend(fontsize=8, ncol=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def plot_tradeoff(results, filename="fig_tradeoff.png"):
    """
    dev の θ の探索の全ての組について，80種類以外の物体を名前も正しく当てた割合（open F の80種類以外の再現率）と，
    COCO の F値（左），COCO F80（右）の関係を描く（各条件の上側の境界）．

    Args:
        results (list[dict]): run_search の結果．
        filename (str): 保存するファイル名．
    """
    a = {x["fix"]: x for x in results if x["stage"] == "A"}
    conds = [("ex036 best", a[False]), ("+COCO-name fix", a[True]), ("+group score (keep80 best)", best_fixed(results, "keep80"))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, col, name in ((axes[0], "coco_f1", "COCO F (all kept boxes)"), (axes[1], "coco80_f1", "COCO F80 (COCO-named boxes only)")):
        for label, c in conds:
            curve = pd.read_csv(os.path.join(OUTPUT_DIR, "E2_search", cond_name(c), "theta_search_dev.csv"))
            curve = curve[curve[col] > 0.25].sort_values(col, ascending=False)
            frontier = curve.open_recall_noncoco.cummax()
            ax.plot(curve[col], frontier, label=label)
        ax.set_xlabel(name)
        ax.set_ylabel("non-COCO recall with correct name (dev)")
        ax.legend(fontsize=8)
    axes[0].set_title("(a) trade-off with COCO F")
    axes[1].set_title("(b) trade-off with COCO F80")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def ex036_coco80(recs, theta36):
    """
    ex036 の最良の dev の COCO F80（keep80 の基準の制約）．

    Args:
        recs (dict): 名前 → 分割 → 箱ごとの量．
        theta36 (dict): ex036 の最良の θ．

    Returns:
        float: COCO F80．
    """
    r = recs["nofix"]["dev"]
    s = theta_scores(r, raw_scores(r, {"kind": "group", "non": list(COCO_EXPONENTS)}), theta36)
    return E26_TRAIN.coco_f1(r, coco80_scores(r, s))[0]["f1"]


def ex036_theta():
    """
    ex036 の最良の条件で選んだ θ と，基準の θ．

    Returns:
        tuple[dict, dict]: 基準の θ，ex036 の最良の θ．
    """
    s = json.load(open(os.path.join(E36_OUTPUT, "E2_judge", "selected.json")))
    t = s["best_b"]["open"]["theta"]["open"]
    return s["baseline_theta"], {"theta_coco": t["theta_coco"], "theta_non": t["theta_non"]}


def train():
    """
    箱ごとの量を作り，E1〜E3 を実行する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    verified = lvis_verified()
    records = {sp: load_records(sp) for sp in SPLITS}
    vlm = {sp: load_vlm(sp) for sp in SPLITS}
    recs = {"baseline": {sp: baseline_records(records[sp], vlm[sp], verified) for sp in SPLITS},
            "nofix": {sp: with_vlm(records[sp], vlm[sp], False, verified) for sp in SPLITS},
            "fix": {sp: with_vlm(records[sp], vlm[sp], True, verified) for sp in SPLITS}}
    theta0, theta36 = ex036_theta()
    table, auc_df = run_diagnosis(recs, noncoco, theta36, coco)
    plot_diagnosis(table, auc_df)
    coco_ref = json.load(open(os.path.join(E36_OUTPUT, "E2_judge", "selected.json")))["baseline_dev_coco_f1"]
    _, results = run_search(recs, noncoco, coco_ref, ex036_coco80(recs, theta36))
    methods = test_methods(results, theta0, theta36)
    save_json({"methods": [{"method": m[0], "records": m[1], "condition": m[2], "theta": m[3]} for m in methods]},
              os.path.join(OUTPUT_DIR, "E2_search", "selected.json"))
    test = run_test(recs, fine, noncoco, methods)
    plot_summary(test)
    plot_tradeoff(results)


if __name__ == "__main__":
    train()
