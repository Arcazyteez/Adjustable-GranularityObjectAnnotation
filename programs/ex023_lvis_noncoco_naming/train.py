"""
ex023：COCO の80クラス以外の物体（非COCO物体）の命名の評価（order_057）．

これまでの評価（ex020，ex021）は，細かい名前の正解を COCO のキャプションから作るため，COCO のクラスの物体しか名前を評価できず，
非COCO物体は LVIS の注釈で「箱で囲めたか」（再現率）しか評価していなかった．
LVIS v1 の各カテゴリには WordNet の Synset が付いているため，これを細かい正解として非COCO物体の名前を評価する．
学習は行わず，学習済みのモデルの推論と評価のみを行う．閾値などは COCO の dev で選んだもの（ex020，ex021）を主とし，
LVIS の dev の hF で選び直した条件も併記する．

データ：COCO val2017 の dev 500枚，test 500枚（ex017 の分割）のうち LVIS v1 val の注釈がある画像の非COCO物体（ex018 の定義）．

評価（ex020 と同じ VG.pdf の式(8)）：
- hP，hR，hF：出力と正解の Synset 自身と，深さ4以上の上位語の集合（COCO の80クラスは深さによらず含める）で求め，物体の和で集計する
- 出力の種類：exact（正解の Synset と一致），finer（正解の真の下位語．正解より細かく正しい），
  coarse_correct（正解の評価の集合に入る上位語．粗いが正しい），wrong（その他），none（出力なし）
- 命名の正解率 = (exact + finer + coarse_correct) / n，正解以上に細かい割合 = (exact + finer) / n

実験：
- E0_coverage：正解の Synset が辞書（VG の木）に含まれる割合（自身，下位語，上位語のみ，無し）
- E1_gt：正解のボックス × F ∈ {CLIP-ViT-B32，Alpha-CLIP crop，Alpha-CLIP context1.5} × 命名の手順
  {coarse，wn_hyponym，vg_flat，vg_subtree}．条件は COCO の dev で選んだもの（fixed）と LVIS の dev の hF で選んだもの（lvis_dev）
- E2_pipeline：提案の判定（ex021 の E3_detector，nms_contain，mass_joint，mass ラベル，θ は COCO の dev の F値で選んだもの）で，
  検出器 D ∈ {OWLv2@20，OWLv2@50，YOLO11x，DETR} × Alpha-CLIP crop の箱を，非COCO物体とクラス非依存に対応付け（IoU 0.5 以上），
  式6 で残した箱（kept）と，式6 の前の全ての箱（all）で名前を評価する
差は画像単位の対応のあるブートストラップで検定する．

使い方：`python train.py`（全て），`python train.py e0|e1|e2|figures`．
"""
import itertools
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import (DATASET_DIR, OUTPUT_DIR, coverage_kind, gt_boxes, load_module, noncoco_instances, synset_depth)
from model import PROCEDURES, load_namer, name_regions, top_words, wn_chain_rows

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E21_DATA, E21_MODEL, E21_TRAIN = load_module("ex021")
save_json, box_iou, greedy_match, safe_div = E17_TRAIN.save_json, E17_TRAIN.box_iou, E17_TRAIN.greedy_match, E17_TRAIN.safe_div
eval_set, descendants = E20_DATA.eval_set, E20_DATA.descendants
hierarchical_metrics, bootstrap_hf, paired_bootstrap_hf = (E20_TRAIN.hierarchical_metrics, E20_TRAIN.bootstrap_hf,
                                                           E20_TRAIN.paired_bootstrap_hf)

SEED = 0
SPLITS = ["dev", "test"]
EMBEDDERS = ["CLIP-ViT-B32", "AlphaCLIP-ViT-B16_crop", "AlphaCLIP-ViT-B16_context1.5"]
PROPOSED_EMB = "AlphaCLIP-ViT-B16_crop"
STATUSES = ["exact", "finer", "coarse_correct", "wrong", "none"]
GRIDS = {"coarse": [{}], "wn_hyponym": E20_TRAIN.GRIDS["wn_hyponym"], "vg_flat": E20_TRAIN.GRIDS["vg_flat"],
         "vg_subtree": E20_TRAIN.GRIDS["vg_subtree"]}
E2_DETECTORS = ["OWLv2@20", "OWLv2@50", "YOLO11x", "DETR"]
N_EXAMPLES = 8
SHORT = {"CLIP-ViT-B32": "CLIP", "AlphaCLIP-ViT-B16_crop": "Alpha-crop", "AlphaCLIP-ViT-B16_context1.5": "Alpha-context1.5"}
PROC_JA = {"coarse": "80種類だけ", "wn_hyponym": "1段ずつ下る（前回）", "vg_flat": "辞書から1語", "vg_subtree": "枝ごとに足す（今回）"}


def result_dir(experiment, method, condition, seed=SEED):
    """
    結果の保存先 outputs/ex023_lvis_noncoco_naming/{実験}/{手法}/{条件}/{seed}/ を返す（作成する）．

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


def fixed_params():
    """
    COCO の dev で選んだ命名の条件（ex020 の E2_pipeline の New と Old）を返す．

    Returns:
        dict[str, dict]: 手順 → 条件．vg_subtree と vg_flat は New（OWLv2 + Alpha-CLIP），wn_hyponym は Old（前回の提案手法）．
    """
    base = os.path.join(E20_DATA.OUTPUT_DIR, "E2_pipeline")
    load = lambda name: json.load(open(os.path.join(base, name, "summary.json")))["params"]   # noqa: E731
    return {"coarse": {}, "wn_hyponym": load("Old+wn_hyponym"), "vg_flat": load("New+vg_flat"), "vg_subtree": load("New+vg_subtree")}


# ---------------------------------------------------------------------------
# 特徴の計算
# ---------------------------------------------------------------------------
def cached_gt_features(pool, coco, emb_name, boxes_by_image, split):
    """
    非COCO物体の正解のボックスの特徴をキャッシュから読み込み，無ければ計算して DATASET_DIR に保存する．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        emb_name (str): ex019 の EMBEDDER_SPECS のキー．
        boxes_by_image (dict[int, np.ndarray]): 画像ID → ボックス（G×4）．
        split (str): 分割の名前．

    Returns:
        dict[int, torch.Tensor]: 画像ID → L2正規化した特徴（G×D）．
    """
    path = os.path.join(DATASET_DIR, f"feat_noncoco_{split}_{emb_name}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    embedder = pool.get(emb_name)
    out = {}
    for i, boxes in tqdm(boxes_by_image.items(), desc=f"feat {split} {emb_name}", leave=False):
        out[i] = E19_TRAIN.region_features(embedder, emb_name, E19_DATA.load_image(coco, i), boxes).cpu()
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save(out, path)
    return out


def cached_wn_chains(pool, emb_name, feats, split):
    """
    前回の提案手法の出力の列をキャッシュから読み込み，無ければ求めて DATASET_DIR に保存する．

    Args:
        pool: ex019 の EmbedderPool．
        emb_name (str): F の名前．
        feats (dict[int, torch.Tensor]): cached_gt_features の戻り値．
        split (str): 分割の名前．

    Returns:
        dict[int, list[list[dict]]]: 画像ID → 領域ごとの出力の列．
    """
    path = os.path.join(DATASET_DIR, f"chains_noncoco_{split}_{emb_name}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    embedder = pool.get(emb_name)
    out = {i: wn_chain_rows(embedder, f) for i, f in tqdm(feats.items(), desc=f"WordNet {split} {emb_name}", leave=False)}
    torch.save(out, path)
    return out


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------
def instance_score(pred, gt):
    """
    1つの非COCO物体の出力を評価する．

    Args:
        pred (str | None): 出力の Synset 名（出力なしは None）．
        gt (str): 正解の Synset 名（LVIS）．

    Returns:
        dict: "inter"（|P∩G|），"n_pred"（|P|），"n_gt"（|G|），"status"（STATUSES のいずれか）．
    """
    G = eval_set(gt)
    P = eval_set(pred) if pred else frozenset()
    if pred is None:
        status = "none"
    elif pred == gt:
        status = "exact"
    elif pred in descendants(gt):
        status = "finer"
    elif pred in G:
        status = "coarse_correct"
    else:
        status = "wrong"
    return {"inter": len(P & G), "n_pred": len(P), "n_gt": len(G), "status": status}


def evaluate(instances, outs, keep_rows=False):
    """
    非COCO物体の出力を評価する（metrics_func に相当）．

    Args:
        instances (dict[int, list[dict]]): noncoco_instances の戻り値．
        outs (dict[int, dict[int, tuple[str | None, str]]]): 画像ID → {正解のインデックス: (出力の Synset 名, 表示の語)}．
                                                               対応する出力が無い正解は含めない（none として数える）．
        keep_rows (bool): 物体ごとの結果を返すかどうか．

    Returns:
        tuple[dict, np.ndarray, list[dict]]: 指標，画像ごとの計数（N×3：|P∩G|，|P|，|G|），物体ごとの結果．
    """
    counts, rows, status, depths = [], [], dict.fromkeys(STATUSES, 0), []
    for i, items in instances.items():
        c = np.zeros(3)
        for g, item in enumerate(items):
            pred, label = outs.get(i, {}).get(g, (None, ""))
            r = instance_score(pred, item["synset"])
            c += [r["inter"], r["n_pred"], r["n_gt"]]
            status[r["status"]] += 1
            if pred:
                depths.append(synset_depth(pred))
            if keep_rows:
                rows.append({"image_id": i, "gt_index": g, "lvis_name": item["name"], "gt_synset": item["synset"],
                             "output": label, "output_synset": pred, "status": r["status"]})
        counts.append(c)
    counts = np.array(counts).reshape(-1, 3)
    n = sum(status.values())
    m = hierarchical_metrics(counts.sum(0))
    m.update({"n_instances": n, "n_images": len(instances),
              "name_acc": safe_div(status["exact"] + status["finer"] + status["coarse_correct"], n),
              "fine_acc": safe_div(status["exact"] + status["finer"], n), "exact_acc": safe_div(status["exact"], n),
              **{f"rate_{k}": safe_div(v, n) for k, v in status.items()}, **{f"n_{k}": v for k, v in status.items()},
              "mean_output_wn_depth": float(np.mean(depths)) if depths else float("nan")})
    return m, counts, rows


def gt_outputs(names_by_image):
    """
    正解のボックスの出力（領域のインデックス = 正解のインデックス）を evaluate の形にする．

    Args:
        names_by_image (dict[int, list[tuple]]): 画像ID → 領域ごとの出力．

    Returns:
        dict[int, dict[int, tuple]]: 画像ID → {正解のインデックス: 出力}．
    """
    return {i: dict(enumerate(v)) for i, v in names_by_image.items()}


def params_name(params):
    """
    条件の辞書を文字列にする（ex020 の params_name）．

    Args:
        params (dict): 条件．

    Returns:
        str: 例 "T=1,tau=0.05"（条件が無い場合は "-"）．
    """
    return E20_TRAIN.params_name(params)


# ---------------------------------------------------------------------------
# E0：辞書の網羅率
# ---------------------------------------------------------------------------
def run_e0(instances):
    """
    E0_coverage：非COCO物体の正解の Synset が辞書で表せる割合を，物体単位とカテゴリ単位で求める．

    Args:
        instances (dict[str, dict]): 分割 → noncoco_instances の戻り値．

    Returns:
        pd.DataFrame: 分割 × 単位ごとの割合の表．
    """
    rows = []
    for split in SPLITS:
        items = [g for v in instances[split].values() for g in v]
        cats = sorted({g["synset"] for g in items})
        for unit, synsets in (("instance", [g["synset"] for g in items]), ("category", cats)):
            kinds = pd.Series([coverage_kind(s) for s in synsets]).value_counts()
            rows.append({"split": split, "unit": unit, "n": len(synsets),
                         **{f"rate_{k}": kinds.get(k, 0) / len(synsets) for k in ("exact", "descendant", "ancestor", "none")}})
    df = pd.DataFrame(rows)
    d = os.path.join(OUTPUT_DIR, "E0_coverage")
    os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, "coverage.csv"), index=False)
    cat_rows = [{"lvis_name": g["name"], "synset": g["synset"], "coverage": coverage_kind(g["synset"])}
                for g in (x for v in instances["test"].values() for x in v)]
    pd.DataFrame(cat_rows).value_counts().rename("n_test").reset_index().to_csv(os.path.join(d, "categories_test.csv"), index=False)
    print(df.round(3).to_string())
    return df


# ---------------------------------------------------------------------------
# E1：正解のボックスでの命名
# ---------------------------------------------------------------------------
def prepare_gt(pool, coco, instances, emb_name, split):
    """
    正解のボックスの特徴，コサイン類似度，前回の提案手法の出力の列を求める．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        instances (dict[int, list[dict]]): noncoco_instances の戻り値．
        emb_name (str): F の名前．
        split (str): 分割の名前．

    Returns:
        dict: "namer"（TreeNamer），"cos"（画像ID → G×W），"chains"（画像ID → 出力の列）．
    """
    feats = cached_gt_features(pool, coco, emb_name, gt_boxes(instances), split)
    namer = load_namer(pool.get(emb_name))
    cos = {i: namer.cosine(f) if len(f) else np.zeros((0, len(namer.word_nodes)), np.float32) for i, f in feats.items()}
    return {"namer": namer, "cos": cos, "chains": cached_wn_chains(pool, emb_name, feats, split)}


def name_all(prep, procedure, params):
    """
    全ての画像の正解のボックスに名前を付ける．

    Args:
        prep (dict): prepare_gt の戻り値．
        procedure (str): 命名の手順．
        params (dict): 条件．

    Returns:
        dict[int, list[tuple]]: 画像ID → 領域ごとの出力．
    """
    return {i: name_regions(prep["namer"], c, prep["chains"][i], procedure, params) for i, c in prep["cos"].items()}


def evaluate_procedure(emb_name, procedure, preps, instances, fixed):
    """
    1つの (F, 手順) について，条件の格子の dev と test の指標を保存し，fixed と lvis_dev の条件の結果を返す．

    Args:
        emb_name (str): F の名前．
        procedure (str): 命名の手順．
        preps (dict[str, dict]): 分割 → prepare_gt の戻り値．
        instances (dict[str, dict]): 分割 → noncoco_instances の戻り値．
        fixed (dict): COCO の dev で選んだ条件．

    Returns:
        dict: "fixed" と "lvis_dev" → {"params"，"dev"，"test"，"counts"（test の N×3）}．
    """
    method = f"{SHORT[emb_name]}+{procedure}"
    out_dir = os.path.join(OUTPUT_DIR, "E1_gt", method)
    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.exists(summary_path):
        summary = json.load(open(summary_path))
        for sel in ("fixed", "lvis_dev"):
            summary[sel]["counts"] = np.load(os.path.join(result_dir("E1_gt", method, sel), "counts_test.npy"))
        return summary
    os.makedirs(out_dir, exist_ok=True)
    grid = {s: [] for s in SPLITS}
    for params, split in itertools.product(GRIDS[procedure], SPLITS):
        m, _, _ = evaluate(instances[split], gt_outputs(name_all(preps[split], procedure, params)))
        grid[split].append({"params": params_name(params), **m})
    for split in SPLITS:
        pd.DataFrame(grid[split]).to_csv(os.path.join(out_dir, f"grid_{split}.csv"), index=False)
    best = max(range(len(GRIDS[procedure])), key=lambda k: (grid["dev"][k]["hF"], -k))
    summary = {"method": method, "embedder": emb_name, "procedure": procedure}
    for sel, params in (("fixed", fixed), ("lvis_dev", GRIDS[procedure][best])):
        res = {"params": params}
        for split in SPLITS:
            m, counts, rows = evaluate(instances[split], gt_outputs(name_all(preps[split], procedure, params)), keep_rows=True)
            res[split] = m | {"hF_ci95": bootstrap_hf(counts)}
            d = result_dir("E1_gt", method, sel)
            np.save(os.path.join(d, f"counts_{split}.npy"), counts)
            pd.DataFrame(rows).to_csv(os.path.join(d, f"rows_{split}.csv"), index=False)
            save_json({"params": params, "split": split, **res[split]}, os.path.join(d, f"metrics_{split}.json"))
        summary[sel] = res
    save_json(summary, summary_path)
    for sel in ("fixed", "lvis_dev"):
        summary[sel]["counts"] = np.load(os.path.join(result_dir("E1_gt", method, sel), "counts_test.npy"))
    return summary


def run_e1(pool, coco, instances):
    """
    E1_gt：正解のボックスで，F と命名の手順の全ての組を評価する．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        instances (dict[str, dict]): 分割 → noncoco_instances の戻り値．

    Returns:
        dict: 手法名 → evaluate_procedure の戻り値．
    """
    fixed = fixed_params()
    results = {}
    for emb_name in EMBEDDERS:
        preps = {s: prepare_gt(pool, coco, instances[s], emb_name, s) for s in SPLITS}
        for procedure in PROCEDURES:
            r = evaluate_procedure(emb_name, procedure, preps, instances, fixed[procedure])
            results[r["method"]] = r
            print(r["method"], {sel: (params_name(r[sel]["params"]), round(r[sel]["test"]["hF"], 3),
                                      round(r[sel]["test"]["name_acc"], 3)) for sel in ("fixed", "lvis_dev")})
    return results


def e1_tables(results):
    """
    E1_gt の test の表と，主な対の検定の表を保存する．

    Args:
        results (dict): run_e1 の戻り値．

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 結果の表と検定の表．
    """
    keys = ["hP", "hR", "hF", "hF_ci95", "name_acc", "fine_acc", "exact_acc", *[f"rate_{k}" for k in STATUSES],
            "mean_output_wn_depth", "n_instances"]
    rows = [{"method": n, "embedder": r["embedder"], "procedure": r["procedure"], "selection": sel,
             "params": params_name(r[sel]["params"]), "dev_hF": r[sel]["dev"]["hF"], **{k: r[sel]["test"][k] for k in keys}}
            for n, r in results.items() for sel in ("fixed", "lvis_dev")]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "summary_test.csv"), index=False)
    p = SHORT[PROPOSED_EMB]
    pairs = [(f"{p}+{proc}", f"{p}+vg_subtree") for proc in ("coarse", "wn_hyponym", "vg_flat")]
    pairs += [(f"{SHORT[e]}+vg_subtree", f"{p}+vg_subtree") for e in EMBEDDERS if e != PROPOSED_EMB]
    sig = pd.DataFrame([{"a": a, "b": b, **paired_bootstrap_hf(results[a]["fixed"]["counts"], results[b]["fixed"]["counts"])}
                        for a, b in pairs])
    sig.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "paired_bootstrap_test.csv"), index=False)
    return df, sig


# ---------------------------------------------------------------------------
# E2：検出から命名までの全体の流れ
# ---------------------------------------------------------------------------
def load_sources(detector, split):
    """
    ex021 のキャッシュから，検出器 × Alpha-CLIP crop の箱ごとの量を読み込む．

    Args:
        detector (str): E2_DETECTORS のいずれか．
        split (str): 分割の名前．

    Returns:
        list[dict]: ex021 の build_source の戻り値（画像ごとの "boxes"，"det_scores"，"out_sub" など）．
    """
    det, _, budget = detector.partition("@")
    path = os.path.join(E21_DATA.DATASET_DIR, f"source_{det}{budget}_{PROPOSED_EMB}_{split}.pt")
    return torch.load(path, weights_only=False)


def pipeline_outputs(source, instances, keep_scores, theta):
    """
    残した箱を非COCO物体に対応付け（検出スコアの降順，クラス非依存，IoU 0.5 以上），対応した箱の名前を返す．

    Args:
        source (list[dict]): load_sources の戻り値．
        instances (dict[int, list[dict]]): noncoco_instances の戻り値．
        keep_scores (list[np.ndarray] | None): 画像ごとの判定のスコア（None なら全ての箱を残す）．
        theta (float): 判定の閾値 θ．

    Returns:
        tuple[dict, float]: 画像ID → {正解のインデックス: 出力}，1枚あたりの残した箱の数．
    """
    outs, n_boxes = {}, 0
    for k, r in enumerate(source):
        i = r["image_id"]
        if i not in instances:
            continue
        keep = np.ones(len(r["boxes"]), bool) if keep_scores is None else keep_scores[k] >= theta
        idx = np.where(keep)[0]
        n_boxes += len(idx)
        gt = np.array([g["box"] for g in instances[i]], np.float32).reshape(-1, 4)
        order = list(np.argsort(-r["det_scores"][idx], kind="stable"))
        pairs = greedy_match(box_iou(r["boxes"][idx], gt), order)
        outs[i] = {g: tuple(r["out_sub"][idx[p]]) for p, g in pairs.items()}
    return outs, n_boxes / max(len(instances), 1)


def run_e2(instances):
    """
    E2_pipeline：提案の判定で残した箱（kept）と式6 の前の全ての箱（all）で，非COCO物体を囲めたかと名前を評価する．

    Args:
        instances (dict[str, dict]): 分割 → noncoco_instances の戻り値．

    Returns:
        tuple[pd.DataFrame, dict]: test の表，手法名 → test の計数（N×3）．
    """
    rows, counts = [], {}
    for detector, split in itertools.product(E2_DETECTORS, SPLITS):
        name = f"{detector}_{SHORT[PROPOSED_EMB]}_proposed"
        config = json.load(open(os.path.join(E21_DATA.OUTPUT_DIR, "E3_detector", name, "summary.json")))
        theta = config["f1"]["theta"]
        source = load_sources(detector, split)
        scores = E21_TRAIN.config_scores(E21_TRAIN.with_label(source, config["label"]), config["score_type"], config["dedup"])
        for stage, (keep, th) in {"all": (None, None), "kept": (scores, theta)}.items():
            outs, per_image = pipeline_outputs(source, instances[split], keep, th)
            m, c, r = evaluate(instances[split], outs, keep_rows=True)
            n_found = sum(len(v) for v in outs.values())
            m |= {"boxes_per_image": per_image, "recall": safe_div(n_found, m["n_instances"]),
                  "name_acc_found": safe_div(m["name_acc"] * m["n_instances"], n_found),
                  "fine_acc_found": safe_div(m["fine_acc"] * m["n_instances"], n_found), "hF_ci95": bootstrap_hf(c)}
            d = result_dir("E2_pipeline", name, stage)
            save_json({"theta": th, "subtree_params": config["subtree_params"], "split": split, **m},
                      os.path.join(d, f"metrics_{split}.json"))
            pd.DataFrame(r).to_csv(os.path.join(d, f"rows_{split}.csv"), index=False)
            np.save(os.path.join(d, f"counts_{split}.npy"), c)
            rows.append({"method": name, "detector": detector, "stage": stage, "split": split, "theta": th, **m})
            if split == "test":
                counts[f"{name}_{stage}"] = c
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E2_pipeline", "summary.csv"), index=False)
    return df[df.split == "test"], counts


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def plot_summary(e0, e1, e2, filename="fig_summary.png"):
    """
    E0〜E2 の test の結果をまとめた図を保存する．

    Args:
        e0 (pd.DataFrame): run_e0 の戻り値．
        e1 (pd.DataFrame): e1_tables の結果の表．
        e2 (pd.DataFrame): run_e2 の test の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    cov = e0[(e0.split == "test") & (e0.unit == "instance")].iloc[0]
    labels = ["自身が辞書にある", "下位語だけある", "上位語だけある", "無い"]
    axes[0].bar(labels, [cov[f"rate_{k}"] for k in ("exact", "descendant", "ancestor", "none")],
                color=["#C00000", "#E39B9B", "#4C72B0", "#A0A0A0"])
    axes[0].set_title(f"(a) 正解の語が辞書にあるか（test，{int(cov['n'])}個）")
    axes[0].set_ylabel("物体の割合")
    axes[0].set_ylim(0, 1)
    sub = e1[(e1.selection == "fixed")].copy()
    for j, emb in enumerate(EMBEDDERS):
        s = sub[sub.embedder == emb].set_index("procedure").loc[PROCEDURES]
        axes[1].bar(np.arange(len(PROCEDURES)) + (j - 1) * 0.27, s["hF"], width=0.27, label=SHORT[emb],
                    yerr=np.abs(np.array(s["hF_ci95"].tolist()).T - s["hF"].to_numpy()), capsize=3)
    axes[1].set_xticks(range(len(PROCEDURES)), [PROC_JA[p] for p in PROCEDURES], fontsize=10)
    axes[1].set_title("(b) 正解の箱での hF（test，COCO の dev で選んだ条件）")
    axes[1].set_ylabel("hF")
    axes[1].legend()
    t = e2.set_index(["detector", "stage"])
    x = np.arange(len(E2_DETECTORS))
    for j, (col, stage, label) in enumerate([("recall", "all", "囲めた（式6の前）"), ("recall", "kept", "囲めた（式6で残した）"),
                                             ("name_acc", "kept", "囲めて名前も正しい"), ("fine_acc", "kept", "囲めて正解以上に細かく正しい")]):
        axes[2].bar(x + (j - 1.5) * 0.2, [t.loc[(d, stage), col] for d in E2_DETECTORS], width=0.2, label=label)
    axes[2].set_xticks(x, E2_DETECTORS)
    axes[2].set_title("(c) 全体の流れ（test，Alpha-CLIP crop，提案の判定）")
    axes[2].set_ylabel("非COCO物体の割合")
    axes[2].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def plot_tau(filename="fig_tau_noncoco.png"):
    """
    提案手法（Alpha-CLIP crop，T = 1）の τ を変えたときの非COCO物体の出力の内訳と hF（正解の箱，test）を保存する．

    Args:
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    g = pd.read_csv(os.path.join(OUTPUT_DIR, "E1_gt", f"{SHORT[PROPOSED_EMB]}+vg_subtree", "grid_test.csv"))
    g = g[g.params.str.startswith("T=1,")].copy()
    g["tau"] = g.params.str.extract(r"tau=([0-9.]+)")[0].astype(float)
    g = g[g.tau <= 0.5].sort_values("tau")
    parts = [("rate_exact", "正解と一致", "#C00000"), ("rate_finer", "正解より細かく正しい", "#E39B9B"),
             ("rate_coarse_correct", "粗いが正しい", "#4C72B0"), ("rate_wrong", "間違い", "#A0A0A0"), ("rate_none", "答えなし", "#E6E6E6")]
    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.arange(len(g))
    bottom = np.zeros(len(g))
    for col, label, color in parts:
        ax.bar(x, g[col], bottom=bottom, color=color, label=label, width=0.7)
        bottom += g[col].to_numpy()
    ax.plot(x, g["hF"], "k-o", label="hF")
    ax.set_xticks(x, [f"{t:g}" for t in g.tau])
    ax.set_xlabel("τ")
    ax.set_ylabel("非COCO物体の割合 / hF")
    ax.set_ylim(0, 1)
    ax.set_title("非COCO物体：τ と出力の内訳（正解の箱，Alpha-CLIP crop，T = 1，test）")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def category_table(filename="table_categories_test.csv", min_count=10):
    """
    提案手法（Alpha-CLIP crop + vg_subtree，fixed）の test の結果を LVIS のカテゴリごとに集計する．

    Args:
        filename (str): E1_gt 内のファイル名．
        min_count (int): 表に含めるカテゴリの最小の物体数．

    Returns:
        pd.DataFrame: カテゴリごとの物体数，命名の正解率，正解以上に細かい割合，最も多い出力．
    """
    rows = pd.read_csv(os.path.join(result_dir("E1_gt", f"{SHORT[PROPOSED_EMB]}+vg_subtree", "fixed"), "rows_test.csv"))
    rows["correct"] = rows.status.isin(["exact", "finer", "coarse_correct"])
    rows["fine"] = rows.status.isin(["exact", "finer"])
    t = rows.groupby("lvis_name").agg(n=("status", "size"), name_acc=("correct", "mean"), fine_acc=("fine", "mean"),
                                      top_output=("output", lambda s: s.value_counts().index[0] if s.notna().any() else ""))
    t = t[t.n >= min_count].sort_values("n", ascending=False)
    t.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", filename))
    return t


def size_table(instances, filename="table_size_test.csv"):
    """
    提案手法（Alpha-CLIP crop + vg_subtree，fixed）と CLIP の test の結果を，物体の大きさ（COCO の基準：面積 32²，96² 画素）ごとに集計する．

    Args:
        instances (dict[int, list[dict]]): test の noncoco_instances の戻り値．
        filename (str): E1_gt 内のファイル名．

    Returns:
        pd.DataFrame: 手法 × 大きさごとの物体数，命名の正解率，正解以上に細かい割合．
    """
    out = []
    for emb in (PROPOSED_EMB, "CLIP-ViT-B32"):
        rows = pd.read_csv(os.path.join(result_dir("E1_gt", f"{SHORT[emb]}+vg_subtree", "fixed"), "rows_test.csv"))
        area = [(lambda b: (b[2] - b[0]) * (b[3] - b[1]))(instances[i][g]["box"]) for i, g in zip(rows.image_id, rows.gt_index)]
        rows["size"] = pd.cut(area, [0, 32 ** 2, 96 ** 2, np.inf], labels=["small", "medium", "large"])
        rows["correct"] = rows.status.isin(["exact", "finer", "coarse_correct"])
        rows["fine"] = rows.status.isin(["exact", "finer"])
        t = rows.groupby("size", observed=False).agg(n=("status", "size"), name_acc=("correct", "mean"), fine_acc=("fine", "mean"),
                                                     rate_person=("output", lambda s: (s == "person").mean())).reset_index()
        out.append(t.assign(method=f"{SHORT[emb]}+vg_subtree"))
    df = pd.concat(out)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", filename), index=False)
    return df


def draw_examples(coco, instances, filename="fig_examples_noncoco.png", n=N_EXAMPLES, seed=SEED):
    """
    非COCO物体の正解の箱と，提案手法（vg_subtree）・80種類だけ（coarse）の出力を並べた図を保存する（test）．

    Args:
        coco (dict): load_coco の戻り値．
        instances (dict[int, list[dict]]): test の noncoco_instances の戻り値．
        filename (str): OUTPUT_DIR 内のファイル名．
        n (int): 例の数．
        seed (int): 例を選ぶ乱数シード．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    p = SHORT[PROPOSED_EMB]
    sub = pd.read_csv(os.path.join(result_dir("E1_gt", f"{p}+vg_subtree", "fixed"), "rows_test.csv"))
    coarse = pd.read_csv(os.path.join(result_dir("E1_gt", f"{p}+coarse", "fixed"), "rows_test.csv"))
    sub["coarse"] = coarse["output"].to_numpy()
    rng = np.random.default_rng(seed)
    picks = []
    for status in ("exact", "finer", "coarse_correct", "wrong"):
        cand = sub[sub.status == status].drop_duplicates("lvis_name")
        picks += list(cand.iloc[rng.permutation(len(cand))[:n // 4]].itertuples())
    fig, axes = plt.subplots(2, n // 2, figsize=(3.2 * (n // 2), 8))
    for ax, r in zip(axes.ravel(), picks):
        image = E19_DATA.load_image(coco, r.image_id)
        x0, y0, x1, y1 = instances[r.image_id][r.gt_index]["box"]
        m = 0.3 * max(x1 - x0, y1 - y0)
        cx0, cy0 = max(0, x0 - m), max(0, y0 - m)
        ax.imshow(image.crop((cx0, cy0, min(image.width, x1 + m), min(image.height, y1 + m))))
        ax.add_patch(plt.Rectangle((x0 - cx0, y0 - cy0), x1 - x0, y1 - y0, fill=False, color="cyan", lw=2))
        ax.set_title(f"正解：{r.lvis_name}\n今回：{r.output}（{r.status}）\n80種類だけ：{r.coarse}", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------
def load_all():
    """
    COCO，分割，非COCO物体の正解を読み込む．

    Returns:
        tuple[dict, dict, dict]: coco，splits，分割 → noncoco_instances の戻り値．
    """
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    instances = {s: noncoco_instances(splits[s]) for s in SPLITS}
    for s in SPLITS:
        print(f"{s}：LVIS の注釈がある画像 {len(instances[s])}枚，非COCO物体 {sum(len(v) for v in instances[s].values())}個")
    return coco, splits, instances


def train(stages=("e0", "e1", "e2", "figures")):
    """
    E0〜E2 と図を実行する．

    Args:
        stages (tuple[str]): 実行する段階．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco, _, instances = load_all()
    e0 = run_e0(instances)
    e1 = e1_sig = e2 = None
    if {"e1", "figures"} & set(stages):
        pool = E19_TRAIN.EmbedderPool()
        e1, e1_sig = e1_tables(run_e1(pool, coco, instances))
        cols = ["method", "selection", "params", "hF", "name_acc", "fine_acc", "rate_wrong", "rate_none"]
        print(e1[cols].round(3).to_string())
        print(e1_sig.round(3).to_string())
    if {"e2", "figures"} & set(stages):
        os.makedirs(os.path.join(OUTPUT_DIR, "E2_pipeline"), exist_ok=True)
        e2, _ = run_e2(instances)
        cols = ["method", "stage", "boxes_per_image", "recall", "hF", "name_acc", "fine_acc", "name_acc_found"]
        print(e2[cols].round(3).to_string())
    if "figures" in stages:
        plot_summary(e0, e1, e2)
        plot_tau()
        print(category_table().head(25).round(3).to_string())
        print(size_table(instances["test"]).round(3).to_string())
        draw_examples(coco, instances["test"])


if __name__ == "__main__":
    train(tuple(sys.argv[1:]) or ("e0", "e1", "e2", "figures"))
