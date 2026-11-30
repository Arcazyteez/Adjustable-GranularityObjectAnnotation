"""
ex025：Alpha-CLIP の混合（crop と context2 を半分ずつ）を，OWLv2 の箱を使う全体の流れで評価する（order_059）．

学習は行わない．今の提案手法（ex021 の E3_detector の OWLv2@50_Alpha-crop_proposed）と同じ検出と判定で，
名前を付ける語の確率だけを p = w p_crop + (1 − w) p_context2 に替える．
- 検出：OWLv2@50（ex019 の dev の閾値）
- 判定：重複・部分の除去は nms_contain，式6 のスコアは mass_joint，80種類の名前は枝の合計が最大のクラス（mass ラベル）
- 命名：T = 1，τ = 0.05（ex020 で選んだもの）
- θ：ex021 と同じく dev の COCO の F値が最大の値（"f1"）と，dev の hF が最大の値（"hf"）を選ぶ．主な結果は "f1"

条件（CONDITIONS）：crop（w = 1．今の提案手法を同じコードで再計算したもの），mix_context2_w0.5（w = 0.5）．

評価（test）：
- COCO の物体（ex021 の all_metrics）：80種類の名前の Top-1，適合率，再現率，F値，hF，命名の正解率，細かくて正しい割合，人物の再現率
- 80種類以外の物体（ex023 の評価）：式6 の前の全ての箱（all）と式6 で残した箱（kept）で，囲めた割合，hF，名前の正解率，正解以上に細かい割合
差は画像単位の対応のあるブートストラップで検定する（crop との比較）．
ex021 の evaluate_config をそのまま使うため，その保存先（E21_TRAIN.OUTPUT_DIR）を ex025 の OUTPUT_DIR に替えて呼ぶ．
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, load_instances, load_module
from model import mixed_quantities

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E21_DATA, E21_MODEL, E21_TRAIN = load_module("ex021")
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
BUDGET = 50
INPUT_A, INPUT_B = "AlphaCLIP-ViT-B16_crop", "AlphaCLIP-ViT-B16_context2"
CONDITIONS = {"crop": 1.0, "mix_context2_w0.5": 0.5}
SUBTREE_PARAMS = {"T": 1, "tau": 0.05}
JUDGE = {"dedup": "nms_contain", "score_type": "mass_joint", "label": "mass"}
EXPERIMENT = "E1_pipeline"


def build_sources(pool, coco, splits, dets, thresholds, namer, w, split):
    """
    1つの条件の画像ごとの箱の量を求める（DATASET_DIR にキャッシュする．ex021 の build_source と同じ形式）．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        dets (dict): ex019 の load_detections の戻り値．
        thresholds (dict[int, float]): 予算 → OWLv2 の閾値．
        namer (TreeNamer): ex020 の命名器（Alpha-CLIP の語の特徴）．
        w (float): crop の重み．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの "image_id"，"gt_boxes"，"gt_labels"，"boxes"，"det_scores" と箱の量．
    """
    path = os.path.join(DATASET_DIR, f"source_OWLv2{BUDGET}_w{w}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    d = dets[("OWLv2", split)]
    boxes = {i: x["boxes"] for i, x in d.items()}
    fa = E19_TRAIN.cached_features(pool, coco, INPUT_A, boxes, f"OWLv2_{split}")
    fb = E19_TRAIN.cached_features(pool, coco, INPUT_B, boxes, f"OWLv2_{split}")
    out = []
    for i in tqdm(splits[split], desc=f"source w={w} {split}", leave=False):
        scores = np.asarray(d[i]["scores"], np.float32)
        n = int((scores >= thresholds[BUDGET]).sum())
        gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels,
                    "boxes": np.asarray(d[i]["boxes"][:n], np.float32).reshape(-1, 4), "det_scores": scores[:n],
                    **mixed_quantities(namer, fa[i]["feats"][:n], fb[i]["feats"][:n], w, SUBTREE_PARAMS)})
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save(out, path)
    return out


def evaluate_coco(name, w, sources, fine):
    """
    COCO の物体の評価（ex021 の evaluate_config．θ を dev で選ぶ）．

    Args:
        name (str): 条件の名前．
        w (float): crop の重み．
        sources (dict[str, list[dict]]): 分割 → build_sources の戻り値．
        fine (dict[str, dict]): 分割 → fine_instances の戻り値．

    Returns:
        dict: evaluate_config の戻り値．
    """
    E21_TRAIN.OUTPUT_DIR = OUTPUT_DIR     # ex021 の関数の保存先を ex025 に替える
    config = {"source": f"OWLv2@{BUDGET}", "detector": "OWLv2", "budget": BUDGET, "embedder": f"{INPUT_A}+{INPUT_B}",
              "w_crop": w, **JUDGE, "subtree_params": SUBTREE_PARAMS}
    return E21_TRAIN.evaluate_config(name, config, sources, fine, EXPERIMENT)


def evaluate_noncoco(name, sources, noncoco, theta):
    """
    80種類以外の物体の評価（ex023 の pipeline_outputs と evaluate．式6 の前と後）．

    Args:
        name (str): 条件の名前．
        sources (dict[str, list[dict]]): 分割 → build_sources の戻り値．
        noncoco (dict[str, dict]): 分割 → noncoco_instances の戻り値．
        theta (float): dev の F値で選んだ θ．

    Returns:
        tuple[list[dict], dict]: 行（分割 × 段階），(段階) → test の計数（N×3）．
    """
    rows, counts = [], {}
    for split in SPLITS:
        src = E21_TRAIN.with_label(sources[split], JUDGE["label"])
        scores = E21_TRAIN.config_scores(src, JUDGE["score_type"], JUDGE["dedup"])
        for stage, (keep, th) in {"all": (None, None), "kept": (scores, theta)}.items():
            outs, per_image = E23_TRAIN.pipeline_outputs(src, noncoco[split], keep, th)
            m, c, r = E23_TRAIN.evaluate(noncoco[split], outs, keep_rows=True)
            n_found = sum(len(v) for v in outs.values())
            m |= {"boxes_per_image": per_image, "recall": safe_div(n_found, m["n_instances"]),
                  "name_acc_found": safe_div(m["name_acc"] * m["n_instances"], n_found), "hF_ci95": E20_TRAIN.bootstrap_hf(c)}
            d = E21_TRAIN.result_dir(EXPERIMENT, name, f"noncoco_{stage}_{split}")
            save_json({"theta": th, "split": split, **m}, os.path.join(d, "metrics.json"))
            pd.DataFrame(r).to_csv(os.path.join(d, "rows.csv"), index=False)
            np.save(os.path.join(d, "counts.npy"), c)
            rows.append({"condition": name, "split": split, "stage": stage, **m})
            if split == "test":
                counts[stage] = c
    return rows, counts


def significance(results, noncoco_counts):
    """
    mix と crop の差を画像単位の対応のあるブートストラップで検定する（θ は dev の F値で選んだもの）．

    Args:
        results (dict): 条件 → evaluate_coco の戻り値．
        noncoco_counts (dict): 条件 → 段階 → 80種類以外の物体の計数．

    Returns:
        pd.DataFrame: 検定の表（b − a，a は crop）．
    """
    a, b = results["crop"]["counts"]["f1"], results["mix_context2_w0.5"]["counts"]["f1"]
    f1 = E19_TRAIN.paired_bootstrap(a["coco"], b["coco"])
    rows = [{"metric": f"coco_{k}", **f1[k]} for k in ("top1_acc", "f1")]
    rows.append({"metric": "coco_sub_hF", **E20_TRAIN.paired_bootstrap_hf(a["sub"], b["sub"])})
    for stage in ("all", "kept"):
        rows.append({"metric": f"noncoco_hF_{stage}",
                     **E20_TRAIN.paired_bootstrap_hf(noncoco_counts["crop"][stage], noncoco_counts["mix_context2_w0.5"][stage])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, EXPERIMENT, "paired_bootstrap_test.csv"), index=False)
    return df


def plot_summary(coco_df, noncoco_df, filename="fig_summary.png"):
    """
    crop と混合の test の主な指標を並べた図を保存する．

    Args:
        coco_df (pd.DataFrame): COCO の物体の表（θ は dev の F値）．
        noncoco_df (pd.DataFrame): 80種類以外の物体の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    c = coco_df.set_index("condition")
    n = noncoco_df[noncoco_df.split == "test"].set_index(["condition", "stage"])
    items = [("COCO：F値", lambda k: c.loc[k, "f1"]), ("COCO：80種類の Top-1", lambda k: c.loc[k, "top1_acc"]),
             ("COCO：hF", lambda k: c.loc[k, "sub_hF"]), ("COCO：細かくて正しい", lambda k: c.loc[k, "sub_finer_acc"]),
             ("COCO：人物の再現率", lambda k: c.loc[k, "sub_person_recall"]),
             ("80種類以外：囲めた（式6の後）", lambda k: n.loc[(k, "kept"), "recall"]),
             ("80種類以外：名前も正しい（式6の前）", lambda k: n.loc[(k, "all"), "name_acc"]),
             ("80種類以外：名前も正しい（式6の後）", lambda k: n.loc[(k, "kept"), "name_acc"])]
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(items))
    for j, (k, color, label) in enumerate([("crop", "#C00000", "crop（今の提案）"),
                                           ("mix_context2_w0.5", "#4C72B0", "crop と context2 を半分ずつ")]):
        v = [f(k) for _, f in items]
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.38, color=color, label=label)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.38, vi + 0.01, f"{vi:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [t for t, _ in items], rotation=20, ha="right")
    ax.set_ylabel("test")
    ax.set_title("ex025：全体の流れ（OWLv2@50，提案の判定，θ は dev の F値で選択）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    2つの条件の箱の量を求め，COCO の物体と80種類以外の物体を評価し，表，検定，図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    E21_TRAIN.OUTPUT_DIR = OUTPUT_DIR     # ex021 の関数の保存先を ex025 に替える
    os.makedirs(os.path.join(OUTPUT_DIR, EXPERIMENT), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    pool = E19_TRAIN.EmbedderPool()
    namer = E20_MODEL.TreeNamer(pool.get(INPUT_A), E20_DATA.build_tree(), [s for _, s in E19_DATA.coco80_vocab()])
    results, nrows, ncounts = {}, [], {}
    for name, w in CONDITIONS.items():
        sources = {s: build_sources(pool, coco, splits, dets, thresholds, namer, w, s) for s in SPLITS}
        results[name] = evaluate_coco(name, w, sources, fine)
        rows, ncounts[name] = evaluate_noncoco(name, sources, noncoco, results[name]["f1"]["theta"])
        nrows += rows
    coco_df = pd.DataFrame([{"condition": k, "criterion": crit, "theta": r[crit]["theta"], "dev_f1": r[crit]["dev"]["f1"],
                             **r[crit]["test"]} for k, r in results.items() for crit in ("f1", "hf")])
    coco_df.to_csv(os.path.join(OUTPUT_DIR, EXPERIMENT, "summary_coco_test.csv"), index=False)
    noncoco_df = pd.DataFrame(nrows)
    noncoco_df.to_csv(os.path.join(OUTPUT_DIR, EXPERIMENT, "summary_noncoco.csv"), index=False)
    cols = ["condition", "criterion", "theta", "kept_per_image", "top1_acc", "precision", "recall", "f1", "sub_hF",
            "sub_naming_acc", "sub_finer_acc", "sub_person_recall"]
    print(coco_df[cols].round(3).to_string())
    cols = ["condition", "split", "stage", "boxes_per_image", "recall", "hF", "name_acc", "fine_acc", "name_acc_found"]
    print(noncoco_df[cols].round(3).to_string())
    print(significance(results, ncounts).round(3).to_string())
    plot_summary(coco_df[coco_df.criterion == "f1"], noncoco_df)
    ref = json.load(open(os.path.join(E21_DATA.OUTPUT_DIR, "E3_detector", "OWLv2@50_Alpha-crop_proposed", "summary.json")))
    print("ex021 の crop の test の F値（再現の確認）：", round(ref["f1"]["test"]["f1"], 4))


if __name__ == "__main__":
    train()
