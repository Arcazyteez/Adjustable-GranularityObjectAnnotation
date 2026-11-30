"""
ex033：大きい枝への偏りを直す方法の評価（order_068）．学習は行わない．

基準：採用した名前の付け方（ViT-B/16 crop，person を下げる処理 G = 0.1，プロンプトの使い分け，枠の名前は答えなし，T = 1，τ = 0.05）．
- E1_gt：正解の箱で，lift（LIFTS）× topk（TOPKS）× conf（CONFS）の144通りを，COCO の物体と80種類以外の物体で評価する．
  dev の2つの hF の平均（avg_hF）が最大の条件を選び，1つずつ加えた条件（各条件の中で dev が最良の値）と合わせて test で評価する．
- E2_pipeline：選んだ条件を OWLv2@50 の箱に適用し，式6 の open_max（採用）と current で基準と比べる．
平均の枝の合計 m̄ は，細かい名前に使う確率（補正と person を下げる処理の後）の，dev の全ての正解の箱での平均とする．
ex030 の関数（gt_probs，priors，split_probs，pipeline_judge など）を使い，保存先を ex033 に替える．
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
from model import NO_PARAMS, quantities_debiased, subtree_masses

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
E24_DATA = load_module("ex024")[0]
E26_TRAIN = load_module("ex026")[2]
E27_DATA = load_module("ex027")[0]
E28_DATA, E28_MODEL, E28_TRAIN = load_module("ex028")
E30_DATA, E30_MODEL, E30_TRAIN = load_module("ex030")
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
SETS = ["coco", "noncoco"]
TAU = 0.05
BUDGET = 50
LIFTS = [None, 1, 1.5, 2, 3, 5]
TOPKS = [None, 1, 3, 5, 10, 20]
CONFS = [None, 0.01, 0.02, 0.03]


def params_name(params):
    """
    条件の名前．

    Args:
        params (dict): "lift"，"topk"，"conf"．

    Returns:
        str: 例 "lift2_top5_confNone"．
    """
    return f"lift{params['lift']}_top{params['topk']}_conf{params['conf']}"


def fine_probs(namers, probs, prior, data):
    """
    正解の箱の2つの確率（80種類の名前用と細かい名前用，補正と person を下げる処理の後）を，(分割, 集合) ごとに求める．

    Args:
        namers (dict[str, TreeNamer]): ex030 の命名器．
        probs (dict): ex030 の gt_probs の戻り値．
        prior (dict[str, np.ndarray]): プロンプト → π．
        data (dict[str, dict]): 分割 → load_sets の戻り値．

    Returns:
        dict: (分割, 集合) → 画像ID → (p_coarse, p_fine)．
    """
    pw = E30_TRAIN.person_words(namers["single"])
    out = {}
    for split, s in itertools.product(SPLITS, SETS):
        d = data[split][s]
        out[(split, s)] = {}
        for i in d["boxes"]:
            p = {pr: probs[(pr, split, s)][i] for pr in ("single", E30_TRAIN.SPLIT_FINE[0])}
            out[(split, s)][i] = E30_TRAIN.split_probs(p, prior, d["boxes"][i], E27_DATA.person_boxes(data[split], s, i), pw)
    return out


def prior_mass(namer, pp):
    """
    平均の枝の合計 m̄（dev の全ての正解の箱の，細かい名前に使う確率の枝の合計の平均）．

    Args:
        namer (TreeNamer): 命名器．
        pp (dict): fine_probs の戻り値．

    Returns:
        np.ndarray: m̄（N）．
    """
    pf = np.concatenate([v[1] for s in SETS for v in pp[("dev", s)].values() if len(v[1])])
    return subtree_masses(namer, pf).mean(axis=0)


def gt_condition(namer, pp, pm, data, params, keep=False):
    """
    正解の箱で1つの条件を評価する．

    Args:
        namer (TreeNamer): 命名器．
        pp (dict): fine_probs の戻り値．
        pm (np.ndarray): m̄．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        params (dict): 条件．
        keep (bool): 物体ごとの結果と計数を保存するかどうか．

    Returns:
        tuple[list[dict], dict]: 分割ごとの行，集合 → test の計数（keep のとき）．
    """
    rows, counts = [], {}
    for split in SPLITS:
        per_set = {}
        for s in SETS:
            d = data[split][s]
            outs = {i: quantities_debiased(namer, pc, pf, pm, TAU, params)["out_sub"] if len(pc) else []
                    for i, (pc, pf) in pp[(split, s)].items()}
            if s == "coco":
                regions = {"assign": {i: {g: g for g in range(len(b))} for i, b in d["boxes"].items()}}
                m, c, r = E20_TRAIN.evaluate(d["instances"], regions, outs, keep_rows=keep)
            else:
                m, c, r = E23_TRAIN.evaluate(d["instances"], E23_TRAIN.gt_outputs(outs), keep_rows=keep)
            per_set[s] = m
            if keep:
                dd = os.path.join(OUTPUT_DIR, "E1_gt", params_name(params), str(SEED))
                os.makedirs(dd, exist_ok=True)
                np.save(os.path.join(dd, f"counts_{s}_{split}.npy"), c)
                pd.DataFrame(r).to_csv(os.path.join(dd, f"rows_{s}_{split}.csv"), index=False)
                if split == "test":
                    counts[s] = c
        rows.append({"condition": params_name(params), **{k: str(v) for k, v in params.items()}, "split": split,
                     **{f"coco_{k}": per_set["coco"][k] for k in ("hF", "naming_acc", "finer_acc", "rate_none")},
                     **{f"noncoco_{k}": per_set["noncoco"][k] for k in ("hP", "hR", "hF", "name_acc", "fine_acc", "rate_wrong",
                                                                           "rate_none")},
                     "avg_hF": (per_set["coco"]["hF"] + per_set["noncoco"]["hF"]) / 2})
    return rows, counts


def run_gt(namer, pp, pm, data):
    """
    E1_gt：144通りを評価し，dev で選んだ条件と1つずつ加えた条件を test で評価して検定する．

    Args:
        namer (TreeNamer): 命名器．
        pp (dict): fine_probs の戻り値．
        pm (np.ndarray): m̄．
        data (dict[str, dict]): 分割 → load_sets の戻り値．

    Returns:
        dict: dev で選んだ条件．
    """
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_gt"), exist_ok=True)
    grid = []
    for lift, topk, conf in tqdm(list(itertools.product(LIFTS, TOPKS, CONFS)), desc="E1 条件", leave=False):
        grid += gt_condition(namer, pp, pm, data, {"lift": lift, "topk": topk, "conf": conf})[0]
    grid = pd.DataFrame(grid)
    grid.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "grid_all.csv"), index=False)
    dev = grid[grid.split == "dev"]
    parse = lambda v: None if v == "None" else float(v)  # noqa: E731
    best = dev.loc[dev.avg_hF.idxmax()]
    selected = {"lift": parse(best.lift), "topk": None if best.topk == "None" else int(float(best.topk)), "conf": parse(best.conf)}
    ablation = {"base": dict(NO_PARAMS), "selected": selected}
    for key in ("lift", "topk", "conf"):
        others = [k for k in ("lift", "topk", "conf") if k != key]
        g = dev[(dev[others[0]] == "None") & (dev[others[1]] == "None") & (dev[key] != "None")]
        v = g.loc[g.avg_hF.idxmax(), key]
        ablation[f"+{key}"] = dict(NO_PARAMS) | {key: int(float(v)) if key == "topk" else float(v)}
    save_json(ablation, os.path.join(OUTPUT_DIR, "E1_gt", "selected.json"))
    rows, counts = [], {}
    for name, params in ablation.items():
        r, counts[name] = gt_condition(namer, pp, pm, data, params, keep=True)
        rows += [x | {"name": name} for x in r if x["split"] == "test"]
    test = pd.DataFrame(rows)
    test.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "summary_test.csv"), index=False)
    sig = pd.DataFrame([{"b": n, "set": s, **E20_TRAIN.paired_bootstrap_hf(counts["base"][s], counts[n][s])}
                        for n in ablation if n != "base" for s in SETS])
    sig.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "paired_bootstrap_test.csv"), index=False)
    print(dev.sort_values("avg_hF", ascending=False)[["condition", "avg_hF", "coco_hF", "noncoco_hF", "noncoco_name_acc"]]
          .head(8).round(3).to_string())
    cols = ["name", "condition", "avg_hF", "coco_hF", "coco_naming_acc", "coco_finer_acc", "noncoco_hF", "noncoco_name_acc",
            "noncoco_fine_acc", "noncoco_rate_wrong", "noncoco_rate_none"]
    print(test[cols].round(3).to_string())
    print(sig[["b", "set", "diff", "p_value"]].round(3).to_string())
    plot_gt(test)
    return selected


def plot_gt(test, filename="fig_gt.png"):
    """
    E1 の基準，1つずつ加えた条件，選んだ条件の test の結果の図を保存する．

    Args:
        test (pd.DataFrame): E1 の test の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    items = [("coco_hF", "COCO：hF"), ("coco_naming_acc", "COCO：命名の正解率"), ("noncoco_hF", "80種類以外：hF"),
             ("noncoco_name_acc", "80種類以外：名前の正解率"), ("noncoco_rate_wrong", "80種類以外：間違い"),
             ("noncoco_rate_none", "80種類以外：答えなし")]
    t = test.set_index("name")
    fig, axes = plt.subplots(1, len(items), figsize=(22, 4.5))
    colors = ["#C00000" if n == "base" else "#4C72B0" if n == "selected" else "#7F7F7F" for n in t.index]
    for ax, (col, title) in zip(axes, items):
        ax.barh(range(len(t)), t[col], color=colors)
        ax.set_yticks(range(len(t)), t.index)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
    fig.suptitle("ex033 E1：大きい枝への偏りを直す（正解の箱，test）．赤：基準（採用した名前の付け方），灰：1つずつ加えた条件，青：dev で選んだ条件")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=130)
    plt.close(fig)


def pipeline_records(namers, prior, pm, params, feats, dets, thresholds, splits, coco, split, name):
    """
    OWLv2@50 の箱ごとの量（ex030 の split_pipeline_records と同じ計算に，細かい名前の条件を加える）．

    Args:
        namers (dict[str, TreeNamer]): 命名器．
        prior (dict[str, np.ndarray]): プロンプト → π．
        pm (np.ndarray): m̄．
        params (dict): 条件．
        feats (dict): 画像ID → {"feats"}（ex019 のキャッシュ）．
        dets (dict): ex019 の load_detections の戻り値．
        thresholds (dict[int, float]): 予算 → OWLv2 の閾値．
        splits (dict[str, list[int]]): 分割．
        coco (dict): load_coco の戻り値．
        split (str): 分割．
        name (str): キャッシュの名前．

    Returns:
        list[dict]: 画像ごとの箱の量．
    """
    path = os.path.join(DATASET_DIR, f"records_{name}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    namer = namers["single"]
    pw = E30_TRAIN.person_words(namer)
    th = E28_TRAIN.theta_ref()
    d = dets[("OWLv2", split)]
    out = []
    for i in tqdm(splits[split], desc=f"{name} {split}", leave=False):
        scores = np.asarray(d[i]["scores"], np.float32)
        n = int((scores >= thresholds[BUDGET]).sum())
        boxes = np.asarray(d[i]["boxes"][:n], np.float32).reshape(-1, 4)
        f = feats[split][i]["feats"][:n]
        p = {pr: namers[pr].softmax(namers[pr].cosine(f), 1.0) if n else np.zeros((0, len(namer.word_nodes)))
             for pr in ("single", E30_TRAIN.SPLIT_FINE[0])}
        if n:
            q0 = E30_MODEL.quantities(namer, p["single"], TAU, "none")
            refs = E28_MODEL.reference_persons(boxes, q0["label"], q0["coco_mass"] * scores[:n], th)
            pc, pf = E30_TRAIN.split_probs(p, prior, boxes, refs, pw)
            q = quantities_debiased(namer, pc, pf, pm, TAU, params)
        else:
            q = E30_MODEL.quantities(namer, p["single"], TAU, "none")
        q.pop("mass", None)
        gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores[:n],
                    "det": np.array(["OWLv2"] * n), **q})
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save(out, path)
    return out


def run_pipeline(pool, coco, splits, namers, prior, pm, selected):
    """
    E2_pipeline：基準と選んだ条件を，open_max と current の式6 で評価し，検定する．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        namers (dict[str, TreeNamer]): 命名器．
        prior (dict[str, np.ndarray]): プロンプト → π．
        pm (np.ndarray): m̄．
        selected (dict): E1 で選んだ条件．
    """
    os.makedirs(os.path.join(OUTPUT_DIR, "E2_pipeline"), exist_ok=True)
    fine, noncoco = load_instances(coco, splits)
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    feats = {s: E19_TRAIN.cached_features(pool, coco, E30_TRAIN.EMB, {i: x["boxes"] for i, x in dets[("OWLv2", s)].items()}, f"OWLv2_{s}")
             for s in SPLITS}
    conds = {"base": dict(NO_PARAMS), "selected": selected}
    results, rows = {}, []
    for (name, params), judge in itertools.product(conds.items(), ("open_max", "current")):
        recs = {s: pipeline_records(namers, prior, pm, params, feats, dets, thresholds, splits, coco, s, name) for s in SPLITS}
        r = E30_TRAIN.pipeline_judge(name, recs, fine, noncoco, judge)
        results[(name, judge)] = r
        rows.append({"naming": name, "condition": params_name(params), "judge": judge, "theta_coco": r["theta_coco"],
                     "theta_non": r["theta_non"], **r["test"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E2_pipeline", "summary_test.csv"), index=False)
    sig = []
    for judge in ("open_max", "current"):
        a, b = results[("base", judge)]["counts"], results[("selected", judge)]["counts"]
        sig.append({"judge": judge, **{f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["coco"], b["coco"], "coco").items()},
                    **{f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["open"], b["open"], "open").items()},
                    **{f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(a["sub"], b["sub"]).items()}})
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(OUTPUT_DIR, "E2_pipeline", "paired_bootstrap_test.csv"), index=False)
    cols = ["naming", "judge", "kept_per_image", "f1", "top1_acc", "open_f1", "sub_hF", "sub_naming_acc", "sub_finer_acc",
            "sub_person_recall", "noncoco_recall", "noncoco_name_acc", "noncoco_fine_acc"]
    print(df[cols].round(3).to_string())
    print(sig[["judge", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff", "sub_hF_p_value"]]
          .round(3).to_string())


def train():
    """
    正解の箱で条件を選び，全体の流れで評価する．
    """
    E17_MODEL.set_seed(SEED)
    E30_TRAIN.OUTPUT_DIR = OUTPUT_DIR      # ex030 の pipeline_judge の保存先を ex033 に替える
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
    pool = E19_TRAIN.EmbedderPool()
    namers = E30_TRAIN.load_namers(pool)
    probs = E30_TRAIN.gt_probs(pool, coco, data, namers)
    prior = E30_TRAIN.priors(probs)
    pp = fine_probs(namers, probs, prior, data)
    pm = prior_mass(namers["single"], pp)
    os.makedirs(DATASET_DIR, exist_ok=True)
    np.save(os.path.join(DATASET_DIR, "prior_mass.npy"), pm)
    selected = run_gt(namers["single"], pp, pm, data)
    run_pipeline(pool, coco, splits, namers, prior, pm, selected)


if __name__ == "__main__":
    train()
