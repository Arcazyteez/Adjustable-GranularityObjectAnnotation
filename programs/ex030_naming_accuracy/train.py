"""
ex030：名前の正しさを上げる3つの方法の評価（order_064）．学習は行わない．

名前の付け方の基準：Alpha-CLIP crop + person を下げる処理（C = 0.9，A = 0.7，λ = 0.3，G = 0.1），T = 1，τ = 0.05．
- E1_gt（`python train.py gt`）：正解の箱で，プロンプト（PROMPTS）× 語の偏りの補正の強さ η（ETAS）× 枠の名前の扱い（FRAME_RULES）の45通りを，
  COCO の物体（ex020 の評価）と80種類以外の物体（ex023 の評価）で評価する．dev の2つの hF の平均（avg_hF）が最大の条件を選ぶ．
  1つずつ加えた場合（ablation）も test で評価し，基準と比べて検定する．
- E2_pipeline（`python train.py pipeline`）：E1 で選んだ名前の付け方（selected）と，それに枠の名前を答えなしにする処理を加えたもの
  （selected_abstain．正解の箱では hF は下がったが間違いの割合が大きく減ったため，適合率が効く全体の流れで確かめる）を OWLv2@50 の箱に適用し，
  基準の名前の付け方と比べる．
  式6 は current（今の式6，θ 1つ，dev の COCO の F値で選ぶ）と open_max（ex029 で open F が最大だった o^2 m^coco m^fine m^nonother，
  θ 2つ，dev の open F で選ぶ）の2通り．人の箱は ex028 と同じく，処理の前に person と付き式6 のスコアが今の θ 以上の箱．

実験条件の履歴：
- order_064：初版（E1_gt，E2_pipeline）．
- order_065：プロンプトの使い分け（`python train.py split`）．80種類の名前（式5）と80種類の枝の合計は今の1つのプロンプト（補正なし），
  細かい名前（式4）と other 以外の合計は E1 で選んだもの（templates_synonyms，η = 0.25）を使う．枠の扱いは none と abstain．
  正解の箱（E3_split_gt）と全体の流れ（E4_split_pipeline）で評価する．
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

from data import DATASET_DIR, OUTPUT_DIR, load_instances, load_module
from model import FRAME_RULES, PROMPTS, calibrate, quantities, quantities_split, text_features_ensemble

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
E24_DATA = load_module("ex024")[0]
E26_DATA, E26_MODEL, E26_TRAIN = load_module("ex026")
E27_DATA, E27_MODEL = load_module("ex027")[:2]
E28_DATA, E28_MODEL, E28_TRAIN = load_module("ex028")
E29_MODEL = load_module("ex029")[1]
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
SETS = ["coco", "noncoco"]
EMB = "AlphaCLIP-ViT-B16_crop"
TAU = 0.05
BUDGET = 50
PERSON = (0.9, 0.7, 0.3, 0.1)
ETAS = [0, 0.25, 0.5, 0.75, 1]
BASE = ("single", 0, "none")
JUDGES = {"current": ((1, 1, 0, 0), "coco_label", "single", "coco_f1"), "open_max": ((2, 1, 1, 1), "coco_label", "split", "open_f1")}
N_THETA = 15
STATUS_OK = ["exact", "finer", "coarse_correct"]


def cond_name(cond):
    """
    条件 (プロンプト, η, 枠の扱い) の名前．

    Args:
        cond (tuple): (プロンプト, η, 枠の扱い)．

    Returns:
        str: 例 "single_eta0_none"．
    """
    return f"{cond[0]}_eta{cond[1]:g}_{cond[2]}"


# ---------------------------------------------------------------------------
# 語の特徴と確率
# ---------------------------------------------------------------------------
def load_namers(pool):
    """
    プロンプトごとの命名器を作る（語の文の特徴は DATASET_DIR にキャッシュする）．

    Args:
        pool: ex019 の EmbedderPool．

    Returns:
        dict[str, TreeNamer]: プロンプト → 命名器．
    """
    embedder = pool.get(EMB)
    tree = E20_DATA.build_tree()
    coco = [s for _, s in E19_DATA.coco80_vocab()]
    out = {}
    for prompt in PROMPTS:
        namer = E20_MODEL.TreeNamer(embedder, tree, coco)
        path = os.path.join(DATASET_DIR, f"text_{prompt}.pt")
        if not os.path.exists(path):
            os.makedirs(DATASET_DIR, exist_ok=True)
            torch.save(text_features_ensemble(embedder, tree, namer.word_nodes, prompt), path)
        namer.text = torch.load(path)
        out[prompt] = namer
    return out


def person_words(namer):
    """
    枠 person の語か（W，bool）．

    Args:
        namer (TreeNamer): 命名器．

    Returns:
        np.ndarray: 判定．
    """
    return np.array([namer.tree["frame"][n] == "person" for n in namer.word_nodes], bool)


def apply_person(p, boxes, refs, pw):
    """
    person を下げる処理（ex027，G = 0.1）．

    Args:
        p (np.ndarray): 語の確率（K×W）．
        boxes (np.ndarray): 箱（K×4）．
        refs (list[np.ndarray]): 箱ごとの人の箱．
        pw (np.ndarray): 枠 person の語か．

    Returns:
        np.ndarray: 確率（K×W）．
    """
    if len(p) == 0:
        return p
    mask = E27_MODEL.part_mask(boxes, refs, PERSON[0], PERSON[1]) & ~E27_MODEL.person_like_mask(p, pw, PERSON[3])
    return E27_MODEL.suppress_person(p, mask, pw, PERSON[2])


# ---------------------------------------------------------------------------
# E1：正解の箱
# ---------------------------------------------------------------------------
def gt_probs(pool, coco, data, namers):
    """
    正解の箱の語の確率（T = 1，補正の前）を，(プロンプト, 分割, 集合) ごとに求める．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        data (dict[str, dict]): 分割 → ex024 の load_sets の戻り値．
        namers (dict[str, TreeNamer]): load_namers の戻り値．

    Returns:
        dict: (プロンプト, 分割, 集合) → 画像ID → 確率（K×W）．
    """
    feats = {}
    for split in SPLITS:
        f = E19_TRAIN.cached_features(pool, coco, EMB, data[split]["coco"]["boxes"], f"gt_{split}")
        feats[(split, "coco")] = {i: f[i]["feats"] for i in data[split]["coco"]["boxes"]}
        feats[(split, "noncoco")] = E23_TRAIN.cached_gt_features(pool, coco, EMB, data[split]["noncoco"]["boxes"], split)
    out = {}
    for prompt, namer in namers.items():
        for (split, s), f in feats.items():
            out[(prompt, split, s)] = {i: namer.softmax(namer.cosine(x), 1.0) if len(x) else np.zeros((0, len(namer.word_nodes)))
                                       for i, x in f.items()}
    return out


def priors(probs):
    """
    プロンプトごとの語の平均確率 π（dev の全ての正解の箱）．

    Args:
        probs (dict): gt_probs の戻り値．

    Returns:
        dict[str, np.ndarray]: プロンプト → π（W）．
    """
    return {prompt: np.concatenate([p for s in SETS for p in probs[(prompt, "dev", s)].values() if len(p)]).mean(axis=0)
            for prompt in PROMPTS}


def gt_condition(namers, probs, prior, data, cond, keep=False):
    """
    正解の箱で1つの条件を評価する．

    Args:
        namers (dict[str, TreeNamer]): 命名器．
        probs (dict): gt_probs の戻り値．
        prior (dict): priors の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        cond (tuple): (プロンプト, η, 枠の扱い)．
        keep (bool): 物体ごとの結果と計数を保存するかどうか．

    Returns:
        tuple[list[dict], dict]: 分割ごとの行，集合 → test の計数（keep のとき）．
    """
    prompt, eta, rule = cond
    namer = namers[prompt]
    pw = person_words(namer)
    synsets = E20_DATA.class_synsets()
    rows, counts = [], {}
    for split in SPLITS:
        per_set, extra = {}, {}
        for s in SETS:
            d = data[split][s]
            outs, ok, n = {}, 0, 0
            for i, p in probs[(prompt, split, s)].items():
                p = apply_person(calibrate(p, prior[prompt], eta), d["boxes"][i], E27_DATA.person_boxes(data[split], s, i), pw)
                q = quantities(namer, p, TAU, rule)
                outs[i] = q["out_sub"]
                if s == "coco":
                    ok += sum(synsets[l] == synsets[c] for l, c in zip(q["label"], d["classes"][i]))
                    n += len(q["label"])
            if s == "coco":
                regions = {"assign": {i: {g: g for g in range(len(b))} for i, b in d["boxes"].items()}}
                m, c, r = E20_TRAIN.evaluate(d["instances"], regions, outs, keep_rows=keep)
                extra["class_acc"] = safe_div(ok, n)
            else:
                m, c, r = E23_TRAIN.evaluate(d["instances"], E23_TRAIN.gt_outputs(outs), keep_rows=keep)
            per_set[s] = m
            if keep:
                dd = os.path.join(OUTPUT_DIR, "E1_gt", cond_name(cond), str(SEED))
                os.makedirs(dd, exist_ok=True)
                np.save(os.path.join(dd, f"counts_{s}_{split}.npy"), c)
                pd.DataFrame(r).to_csv(os.path.join(dd, f"rows_{s}_{split}.csv"), index=False)
                if split == "test":
                    counts[s] = c
        row = {"condition": cond_name(cond), "prompt": prompt, "eta": eta, "frame_rule": rule, "split": split,
               **{f"coco_{k}": per_set["coco"][k] for k in ("hP", "hR", "hF", "naming_acc", "finer_acc", "rate_none")},
               **{f"noncoco_{k}": per_set["noncoco"][k] for k in ("hP", "hR", "hF", "name_acc", "fine_acc", "rate_wrong", "rate_none")},
               "avg_hF": (per_set["coco"]["hF"] + per_set["noncoco"]["hF"]) / 2, **extra}
        rows.append(row)
    return rows, counts


def run_gt():
    """
    E1_gt：45通りの条件を評価し，dev で選んだ条件と1つずつ加えた条件を test で評価し，検定と図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_gt"), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
    pool = E19_TRAIN.EmbedderPool()
    namers = load_namers(pool)
    probs = gt_probs(pool, coco, data, namers)
    prior = priors(probs)
    np.save(os.path.join(DATASET_DIR, "prior_single.npy"), prior["single"])
    grid = []
    for cond in tqdm(list(itertools.product(PROMPTS, ETAS, FRAME_RULES)), desc="E1 条件", leave=False):
        grid += gt_condition(namers, probs, prior, data, cond)[0]
    grid = pd.DataFrame(grid)
    grid.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "grid_all.csv"), index=False)
    dev = grid[grid.split == "dev"]
    best = dev.loc[dev.avg_hF.idxmax()]
    sel = (best.prompt, float(best.eta), best.frame_rule)
    dev_single = dev[(dev.prompt == "single") & (dev.frame_rule == "none")]
    best_eta = float(dev_single.loc[dev_single.avg_hF.idxmax(), "eta"])
    dev_prompt = dev[(dev.eta == 0) & (dev.frame_rule == "none")]
    best_prompt = dev_prompt.loc[dev_prompt.avg_hF.idxmax(), "prompt"]
    ablation = {"base": BASE, "+frame_descend": ("single", 0, "descend"), "+frame_abstain": ("single", 0, "abstain"),
                "+prior": ("single", best_eta, "none"), "+prompt": (best_prompt, 0, "none"), "selected": sel}
    save_json({k: list(v) for k, v in ablation.items()}, os.path.join(OUTPUT_DIR, "E1_gt", "selected.json"))
    rows, counts = [], {}
    for name, cond in ablation.items():
        r, counts[name] = gt_condition(namers, probs, prior, data, cond, keep=True)
        rows += [x | {"name": name} for x in r]
    test = pd.DataFrame(rows)
    test = test[test.split == "test"]
    test.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "summary_test.csv"), index=False)
    sig = pd.DataFrame([{"b": name, "set": s, **E20_TRAIN.paired_bootstrap_hf(counts["base"][s], counts[name][s])}
                        for name in ablation if name != "base" for s in SETS])
    sig.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "paired_bootstrap_test.csv"), index=False)
    cols = ["name", "condition", "avg_hF", "coco_hF", "coco_naming_acc", "coco_finer_acc", "class_acc", "noncoco_hF",
            "noncoco_name_acc", "noncoco_fine_acc", "noncoco_rate_wrong", "noncoco_rate_none"]
    print(dev.sort_values("avg_hF", ascending=False)[["condition", "avg_hF", "coco_hF", "noncoco_hF", "noncoco_name_acc"]]
          .head(10).round(3).to_string())
    print(test[cols].round(3).to_string())
    print(sig[["b", "set", "diff", "p_value"]].round(3).to_string())
    plot_gt(test)


def plot_gt(test, filename="fig_gt.png"):
    """
    E1 の1つずつ加えた条件の test の結果を並べた図を保存する．

    Args:
        test (pd.DataFrame): E1 の test の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    items = [("coco_hF", "COCO：hF"), ("coco_naming_acc", "COCO：命名の正解率"), ("coco_finer_acc", "COCO：細かくて正しい"),
             ("noncoco_hF", "80種類以外：hF"), ("noncoco_name_acc", "80種類以外：名前の正解率"),
             ("noncoco_fine_acc", "80種類以外：正解以上に細かい"), ("noncoco_rate_wrong", "80種類以外：間違い")]
    t = test.set_index("name")
    names = list(t.index)
    fig, axes = plt.subplots(1, len(items), figsize=(24, 5))
    colors = ["#C00000"] + ["#7F7F7F"] * (len(names) - 2) + ["#4C72B0"]
    for ax, (col, title) in zip(axes, items):
        ax.barh(range(len(names)), t[col], color=colors)
        ax.set_yticks(range(len(names)), names, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.set_xlim(max(0, t[col].min() - 0.05), t[col].max() + 0.02)
    fig.suptitle("ex030 E1：正解の箱（test）．赤：基準，灰：1つずつ加えた条件，青：dev で選んだ条件")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# E2：全体の流れ
# ---------------------------------------------------------------------------
def pipeline_records(pool, coco, splits, dets, thresholds, namers, prior, cond, split):
    """
    1つの名前の付け方で，OWLv2@50 の箱ごとの量を求める（DATASET_DIR にキャッシュする）．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        dets (dict): ex019 の load_detections の戻り値．
        thresholds (dict[int, float]): 予算 → OWLv2 の閾値．
        namers (dict[str, TreeNamer]): 命名器．
        prior (dict[str, np.ndarray]): プロンプト → π．
        cond (tuple): (プロンプト, η, 枠の扱い)．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの箱の量（ex026 の merge_records と同じ形式）．
    """
    path = os.path.join(DATASET_DIR, f"records_{cond_name(cond)}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    prompt, eta, rule = cond
    namer = namers[prompt]
    pw = person_words(namer)
    d = dets[("OWLv2", split)]
    feats = E19_TRAIN.cached_features(pool, coco, EMB, {i: x["boxes"] for i, x in d.items()}, f"OWLv2_{split}")
    th = E28_TRAIN.theta_ref()
    out = []
    for i in tqdm(splits[split], desc=f"{cond_name(cond)} {split}", leave=False):
        scores = np.asarray(d[i]["scores"], np.float32)
        n = int((scores >= thresholds[BUDGET]).sum())
        boxes = np.asarray(d[i]["boxes"][:n], np.float32).reshape(-1, 4)
        p = namer.softmax(namer.cosine(feats[i]["feats"][:n]), 1.0) if n else np.zeros((0, len(namer.word_nodes)))
        p = calibrate(p, prior[prompt], eta)
        if n:
            q0 = quantities(namer, p, TAU, rule)
            p = apply_person(p, boxes, E28_MODEL.reference_persons(boxes, q0["label"], q0["coco_mass"] * scores[:n], th), pw)
        q = quantities(namer, p, TAU, rule)
        q.pop("mass")
        gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores[:n],
                    "det": np.array(["OWLv2"] * n), **q})
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save(out, path)
    return out


def pipeline_judge(name, records, fine, noncoco, judge):
    """
    1つの名前の付け方と式6 で，dev で θ を選び，dev と test の指標を保存する．

    Args:
        name (str): 名前の付け方の名前．
        records (dict[str, list[dict]]): 分割 → pipeline_records の戻り値．
        fine (dict): 分割 → fine_instances の戻り値．
        noncoco (dict): 分割 → noncoco_instances の戻り値．
        judge (str): JUDGES のキー．

    Returns:
        dict: "theta_coco"，"theta_non"，"dev"，"test"，"counts"．
    """
    exponents, dedup, mode, crit = JUDGES[judge]
    E26_TRAIN.N_THETA = N_THETA
    raw = {s: [E29_MODEL.judge_scores(r, exponents, dedup) for r in records[s]] for s in SPLITS}
    curve = E26_TRAIN.theta_search(records["dev"], raw["dev"], noncoco["dev"], mode)
    base = os.path.join(OUTPUT_DIR, "E2_pipeline", f"{name}_{judge}")
    os.makedirs(base, exist_ok=True)
    curve.to_csv(os.path.join(base, "theta_search_dev.csv"), index=False)
    b = curve.loc[curve[crit].idxmax()]
    res = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non)}
    for split in SPLITS:
        s = [E26_MODEL.effective_scores(r, x, b.theta_coco, b.theta_non, mode) for r, x in zip(records[split], raw[split])]
        m, counts = E26_TRAIN.test_metrics(records[split], s, fine[split], noncoco[split])
        d = os.path.join(base, f"{split}", str(SEED))
        os.makedirs(d, exist_ok=True)
        save_json({"judge": judge, "theta_coco": res["theta_coco"], "theta_non": res["theta_non"], "split": split, **m},
                  os.path.join(d, "metrics.json"))
        for k, v in counts.items():
            np.save(os.path.join(d, f"counts_{k}.npy"), v)
        res[split] = m
        if split == "test":
            res["counts"] = counts
    return res


def run_pipeline():
    """
    E2_pipeline：基準と E1 で選んだ名前の付け方を，2つの式6 で評価し，表，検定，図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(os.path.join(OUTPUT_DIR, "E2_pipeline"), exist_ok=True)
    selected = json.load(open(os.path.join(OUTPUT_DIR, "E1_gt", "selected.json")))
    sel = tuple(selected["selected"])
    conds = {"base": tuple(selected["base"]), "selected": sel, "selected_abstain": (sel[0], sel[1], "abstain")}
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    pool = E19_TRAIN.EmbedderPool()
    namers = load_namers(pool)
    prior = {"single": np.load(os.path.join(DATASET_DIR, "prior_single.npy"))}
    if conds["selected"][0] != "single" or conds["selected"][1] != 0:
        data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
        prior = priors(gt_probs(pool, coco, data, namers))
    rows, results = [], {}
    for (name, cond), judge in itertools.product(conds.items(), JUDGES):
        records = {s: pipeline_records(pool, coco, splits, dets, thresholds, namers, prior, cond, s) for s in SPLITS}
        r = pipeline_judge(name, records, fine, noncoco, judge)
        results[(name, judge)] = r
        rows.append({"naming": name, "condition": cond_name(cond), "judge": judge, "theta_coco": r["theta_coco"],
                     "theta_non": r["theta_non"], "dev_coco_f1": r["dev"]["f1"], "dev_open_f1": r["dev"]["open_f1"], **r["test"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E2_pipeline", "summary_test.csv"), index=False)
    sig = []
    for judge, other in itertools.product(JUDGES, ("selected", "selected_abstain")):
        a, b = results[("base", judge)]["counts"], results[(other, judge)]["counts"]
        sig.append({"judge": judge, "b": other, **{f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["coco"], b["coco"], "coco").items()},
                    **{f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["open"], b["open"], "open").items()},
                    **{f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(a["sub"], b["sub"]).items()}})
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(OUTPUT_DIR, "E2_pipeline", "paired_bootstrap_test.csv"), index=False)
    cols = ["naming", "judge", "kept_per_image", "f1", "top1_acc", "open_f1", "open_recall_noncoco", "sub_hF", "sub_finer_acc",
            "sub_person_recall", "noncoco_recall", "noncoco_name_acc", "noncoco_fine_acc"]
    print(df[cols].round(3).to_string())
    print(sig[["judge", "b", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff", "sub_hF_p_value"]]
          .round(3).to_string())


# ---------------------------------------------------------------------------
# order_065：プロンプトの使い分け
# ---------------------------------------------------------------------------
SPLIT_COARSE = ("single", 0)                  # 80種類の名前（式5）に使うプロンプトと η
SPLIT_FINE = ("templates_synonyms", 0.25)     # 細かい名前（式4）に使うプロンプトと η（E1 で選んだもの）
SPLIT_CONDS = {"split": "none", "split_abstain": "abstain"}


def split_probs(p_by_prompt, prior, boxes, refs, pw):
    """
    使い分けの2つの確率（補正と person を下げる処理の後）を求める．

    Args:
        p_by_prompt (dict[str, np.ndarray]): プロンプト → 補正の前の確率（K×W）．
        prior (dict[str, np.ndarray]): プロンプト → π．
        boxes (np.ndarray): 箱（K×4）．
        refs (list[np.ndarray]): 箱ごとの人の箱．
        pw (np.ndarray): 枠 person の語か．

    Returns:
        tuple[np.ndarray, np.ndarray]: 80種類の名前に使う確率，細かい名前に使う確率．
    """
    out = []
    for prompt, eta in (SPLIT_COARSE, SPLIT_FINE):
        out.append(apply_person(calibrate(p_by_prompt[prompt], prior[prompt], eta), boxes, refs, pw))
    return out[0], out[1]


def split_gt_condition(namer, probs, prior, data, name, rule):
    """
    正解の箱で使い分けの条件を評価する（E3_split_gt）．

    Args:
        namer (TreeNamer): 命名器（木の構造だけを使う）．
        probs (dict): gt_probs の戻り値．
        prior (dict): priors の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        name (str): 条件の名前．
        rule (str): 枠の名前の扱い．

    Returns:
        tuple[list[dict], dict]: 分割ごとの行，集合 → test の計数．
    """
    pw = person_words(namer)
    synsets = E20_DATA.class_synsets()
    rows, counts = [], {}
    for split in SPLITS:
        per_set, extra = {}, {}
        for s in SETS:
            d = data[split][s]
            outs, ok, n = {}, 0, 0
            for i in d["boxes"]:
                refs = E27_DATA.person_boxes(data[split], s, i)
                pc, pf = split_probs({p: probs[(p, split, s)][i] for p in ("single", SPLIT_FINE[0])}, prior, d["boxes"][i], refs, pw)
                q = quantities_split(namer, pc, pf, TAU, rule) if len(pc) else quantities(namer, pc, TAU, rule)
                outs[i] = q["out_sub"]
                if s == "coco":
                    ok += sum(synsets[l] == synsets[c] for l, c in zip(q["label"], d["classes"][i]))
                    n += len(q["label"])
            if s == "coco":
                regions = {"assign": {i: {g: g for g in range(len(b))} for i, b in d["boxes"].items()}}
                m, c, r = E20_TRAIN.evaluate(d["instances"], regions, outs, keep_rows=True)
                extra["class_acc"] = safe_div(ok, n)
            else:
                m, c, r = E23_TRAIN.evaluate(d["instances"], E23_TRAIN.gt_outputs(outs), keep_rows=True)
            per_set[s] = m
            dd = os.path.join(OUTPUT_DIR, "E3_split_gt", name, str(SEED))
            os.makedirs(dd, exist_ok=True)
            np.save(os.path.join(dd, f"counts_{s}_{split}.npy"), c)
            pd.DataFrame(r).to_csv(os.path.join(dd, f"rows_{s}_{split}.csv"), index=False)
            if split == "test":
                counts[s] = c
        rows.append({"name": name, "split": split,
                     **{f"coco_{k}": per_set["coco"][k] for k in ("hP", "hR", "hF", "naming_acc", "finer_acc", "rate_none")},
                     **{f"noncoco_{k}": per_set["noncoco"][k] for k in ("hP", "hR", "hF", "name_acc", "fine_acc", "rate_wrong", "rate_none")},
                     "avg_hF": (per_set["coco"]["hF"] + per_set["noncoco"]["hF"]) / 2, **extra})
    return rows, counts


def split_pipeline_records(pool, coco, splits, dets, thresholds, namers, prior, rule, split):
    """
    使い分けの名前の付け方で，OWLv2@50 の箱ごとの量を求める（DATASET_DIR にキャッシュする）．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        dets (dict): ex019 の load_detections の戻り値．
        thresholds (dict[int, float]): 予算 → OWLv2 の閾値．
        namers (dict[str, TreeNamer]): 命名器．
        prior (dict[str, np.ndarray]): プロンプト → π．
        rule (str): 枠の名前の扱い．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの箱の量．
    """
    path = os.path.join(DATASET_DIR, f"records_split_{rule}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    namer = namers["single"]
    pw = person_words(namer)
    d = dets[("OWLv2", split)]
    feats = E19_TRAIN.cached_features(pool, coco, EMB, {i: x["boxes"] for i, x in d.items()}, f"OWLv2_{split}")
    th = E28_TRAIN.theta_ref()
    out = []
    for i in tqdm(splits[split], desc=f"split_{rule} {split}", leave=False):
        scores = np.asarray(d[i]["scores"], np.float32)
        n = int((scores >= thresholds[BUDGET]).sum())
        boxes = np.asarray(d[i]["boxes"][:n], np.float32).reshape(-1, 4)
        f = feats[i]["feats"][:n]
        p = {pr: namers[pr].softmax(namers[pr].cosine(f), 1.0) if n else np.zeros((0, len(namer.word_nodes)))
             for pr in ("single", SPLIT_FINE[0])}
        if n:
            q0 = quantities(namer, p["single"], TAU, "none")
            refs = E28_MODEL.reference_persons(boxes, q0["label"], q0["coco_mass"] * scores[:n], th)
            pc, pf = split_probs(p, prior, boxes, refs, pw)
            q = quantities_split(namer, pc, pf, TAU, rule)
        else:
            q = quantities(namer, p["single"], TAU, rule)
        q.pop("mass")
        gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores[:n],
                    "det": np.array(["OWLv2"] * n), **q})
    torch.save(out, path)
    return out


def run_split():
    """
    order_065：プロンプトの使い分けを，正解の箱と全体の流れで評価し，基準と比べて検定する．
    """
    E17_MODEL.set_seed(SEED)
    for e in ("E3_split_gt", "E4_split_pipeline"):
        os.makedirs(os.path.join(OUTPUT_DIR, e), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
    pool = E19_TRAIN.EmbedderPool()
    namers = load_namers(pool)
    probs = gt_probs(pool, coco, data, namers)
    prior = priors(probs)
    # 正解の箱
    counts = {}
    base_rows, counts["base"] = gt_condition(namers, probs, prior, data, BASE, keep=True)
    rows = [r | {"name": "base"} for r in base_rows]
    for name, rule in SPLIT_CONDS.items():
        r, counts[name] = split_gt_condition(namers["single"], probs, prior, data, name, rule)
        rows += r
    gt = pd.DataFrame(rows)
    gt.to_csv(os.path.join(OUTPUT_DIR, "E3_split_gt", "summary.csv"), index=False)
    sig = pd.DataFrame([{"b": name, "set": s, **E20_TRAIN.paired_bootstrap_hf(counts["base"][s], counts[name][s])}
                        for name in SPLIT_CONDS for s in SETS])
    sig.to_csv(os.path.join(OUTPUT_DIR, "E3_split_gt", "paired_bootstrap_test.csv"), index=False)
    cols = ["name", "avg_hF", "coco_hF", "coco_naming_acc", "coco_finer_acc", "class_acc", "noncoco_hF", "noncoco_name_acc",
            "noncoco_fine_acc", "noncoco_rate_wrong"]
    print(gt[gt.split == "test"][cols].round(3).to_string())
    print(sig[["b", "set", "diff", "p_value"]].round(3).to_string())
    # 全体の流れ
    fine, noncoco = load_instances(coco, splits)
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    prows, results = [], {}
    for judge in JUDGES:
        recs = {s: pipeline_records(pool, coco, splits, dets, thresholds, namers, prior, BASE, s) for s in SPLITS}
        results[("base", judge)] = pipeline_judge("base", recs, fine, noncoco, judge)
        for name, rule in SPLIT_CONDS.items():
            recs = {s: split_pipeline_records(pool, coco, splits, dets, thresholds, namers, prior, rule, s) for s in SPLITS}
            results[(name, judge)] = pipeline_judge(name, recs, fine, noncoco, judge)
    for (name, judge), r in results.items():
        prows.append({"naming": name, "judge": judge, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"],
                      "dev_coco_f1": r["dev"]["f1"], "dev_open_f1": r["dev"]["open_f1"], **r["test"]})
    pdf = pd.DataFrame(prows)
    pdf.to_csv(os.path.join(OUTPUT_DIR, "E4_split_pipeline", "summary_test.csv"), index=False)
    psig = []
    for judge, name in itertools.product(JUDGES, SPLIT_CONDS):
        a, b = results[("base", judge)]["counts"], results[(name, judge)]["counts"]
        psig.append({"judge": judge, "b": name,
                     **{f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["coco"], b["coco"], "coco").items()},
                     **{f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["open"], b["open"], "open").items()},
                     **{f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(a["sub"], b["sub"]).items()}})
    psig = pd.DataFrame(psig)
    psig.to_csv(os.path.join(OUTPUT_DIR, "E4_split_pipeline", "paired_bootstrap_test.csv"), index=False)
    cols = ["naming", "judge", "kept_per_image", "f1", "top1_acc", "open_f1", "sub_hF", "sub_naming_acc", "sub_finer_acc",
            "sub_person_recall", "noncoco_recall", "noncoco_name_acc", "noncoco_fine_acc"]
    print(pdf[cols].round(3).to_string())
    print(psig[["judge", "b", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff",
                "sub_hF_p_value"]].round(3).to_string())


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "gt"
    {"gt": run_gt, "pipeline": run_pipeline, "split": run_split}[stage]()
