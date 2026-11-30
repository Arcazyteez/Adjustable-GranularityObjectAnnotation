"""
ex028：人の一部や持ち物の箱で person を下げる処理（ex027）を，全体の流れで評価する（order_062）．

学習は行わない．今の提案手法（OWLv2@50 + Alpha-CLIP crop，nms_contain，式6 は80種類の枝の合計 × 物らしさ，T = 1，τ = 0.05）に処理を加える．
- 人の箱：処理の前に80種類の名前が person で，式6 のスコアが今の提案手法の θ（ex021 の E3_detector で dev の F値で選んだ値）以上の箱
- 条件 CONDITIONS：none（処理なし），dev_selected（ex027 の E2_gate で正解の箱の dev で選んだ C = 0.9，A = 0.7，λ = 0.3，G = 0.5），
  low_harm（同じ C，A，λ で G = 0.1．正解の箱で COCO の物体への悪影響がほぼ無かった条件）
- θ：ex026 と同じく，dev の COCO の F値で選ぶ場合（coco_f1）と dev の open F で選ぶ場合（open_f1）
評価と保存は ex026 の evaluate_condition をそのまま使う（保存先を ex028 に替える）．差は処理なしとの画像単位の対応のあるブートストラップで検定する．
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
from model import quantities_from_probs, reference_persons, suppressed_probs

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E21_DATA = load_module("ex021")[0]
E26_DATA, E26_MODEL, E26_TRAIN = load_module("ex026")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
EMB = "AlphaCLIP-ViT-B16_crop"
TAU = 0.05
BUDGET = 50
CONDITIONS = {"none": None, "dev_selected": (0.9, 0.7, 0.3, 0.5), "low_harm": (0.9, 0.7, 0.3, 0.1)}


def theta_ref():
    """
    人の箱とみなす式6 のスコアの下限（今の提案手法の θ．ex021 の E3_detector で dev の F値で選んだ値）．

    Returns:
        float: θ．
    """
    path = os.path.join(E21_DATA.OUTPUT_DIR, "E3_detector", "OWLv2@50_Alpha-crop_proposed", "summary.json")
    return float(json.load(open(path))["f1"]["theta"])


def build_records(pool, coco, splits, dets, thresholds, namer, person_words, params, split):
    """
    1つの条件の画像ごとの箱の量（ex026 の merge_records と同じ形式）を求める（DATASET_DIR にキャッシュする）．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        dets (dict): ex019 の load_detections の戻り値．
        thresholds (dict[int, float]): 予算 → OWLv2 の閾値．
        namer (TreeNamer): ex020 の命名器．
        person_words (np.ndarray): 枠 person の語か（W，bool）．
        params (tuple | None): (C, A, λ, G)．None なら処理しない．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの箱の量と "part"（処理の対象の箱，K，bool）．
    """
    name = "none" if params is None else "_".join(map(str, params))
    path = os.path.join(DATASET_DIR, f"records_{name}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    d = dets[("OWLv2", split)]
    feats = E19_TRAIN.cached_features(pool, coco, EMB, {i: x["boxes"] for i, x in d.items()}, f"OWLv2_{split}")
    th = theta_ref()
    out = []
    for i in tqdm(splits[split], desc=f"{name} {split}", leave=False):
        scores = np.asarray(d[i]["scores"], np.float32)
        n = int((scores >= thresholds[BUDGET]).sum())
        boxes = np.asarray(d[i]["boxes"][:n], np.float32).reshape(-1, 4)
        f = feats[i]["feats"][:n]
        p = namer.softmax(namer.cosine(f), 1.0) if n else np.zeros((0, len(namer.word_nodes)))
        q = quantities_from_probs(namer, p, TAU)
        part = np.zeros(n, bool)
        if params is not None and n:
            refs = reference_persons(boxes, q["label"], q["coco_mass"] * scores[:n], th)
            p, part = suppressed_probs(p, boxes, refs, person_words, params)
            q = quantities_from_probs(namer, p, TAU)
        gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores[:n],
                    "det": np.array(["OWLv2"] * n), "part": part, **q})
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save(out, path)
    return out


def significance(results):
    """
    各条件と処理なしの差（θ の選び方は同じ）を，COCO の F値，open F，hF で検定する．

    Args:
        results (dict): (条件, 基準) → ex026 の evaluate_condition の基準ごとの結果．

    Returns:
        pd.DataFrame: 検定の表．
    """
    rows = []
    for (name, crit), r in results.items():
        if name == "none":
            continue
        a, b = results[("none", crit)]["counts"], r["counts"]
        rows.append({"b": name, "criterion": crit,
                     **{f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["coco"], b["coco"], "coco").items()},
                     **{f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["open"], b["open"], "open").items()},
                     **{f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(a["sub"], b["sub"]).items()}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_judge", "paired_bootstrap_test.csv"), index=False)
    return df


def plot_summary(df, filename="fig_summary.png"):
    """
    条件 × θ の選び方ごとの test の主な指標を並べた図を保存する．

    Args:
        df (pd.DataFrame): test の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    items = [("f1", "COCO の F値"), ("open_f1", "open F"), ("sub_hF", "COCO の hF"), ("sub_person_recall", "人物の再現率"),
             ("noncoco_recall", "80種類以外：囲めた"), ("noncoco_name_acc", "80種類以外：名前も正しい")]
    fig, axes = plt.subplots(1, len(items), figsize=(20, 5))
    colors = {"none": "#C00000", "dev_selected": "#4C72B0", "low_harm": "#55A868"}
    for ax, (col, title) in zip(axes, items):
        for j, crit in enumerate(["coco_f1", "open_f1"]):
            t = df[df.criterion == crit].set_index("condition")
            for k, name in enumerate(CONDITIONS):
                ax.bar(j + (k - 1) * 0.27, t.loc[name, col], width=0.27, color=colors[name], label=name if j == 0 else None)
        ax.set_xticks([0, 1], ["θ：COCO の F値", "θ：open F"])
        ax.set_title(title)
        lo = df[col].min()
        ax.set_ylim(max(0, lo * 0.9), df[col].max() * 1.05)
    axes[0].legend()
    fig.suptitle("ex028：全体の流れ（OWLv2@50，Alpha-CLIP crop）で person を下げる処理（test）")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=140)
    plt.close(fig)


def train():
    """
    3つの条件の箱の量を求め，ex026 の評価で θ を選び，表，検定，図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    E26_TRAIN.OUTPUT_DIR = OUTPUT_DIR      # ex026 の関数の保存先を ex028 に替える
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_judge"), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    pool = E19_TRAIN.EmbedderPool()
    namer = E20_MODEL.TreeNamer(pool.get(EMB), E20_DATA.build_tree(), [s for _, s in E19_DATA.coco80_vocab()])
    person_words = np.array([namer.tree["frame"][n] == "person" for n in namer.word_nodes], bool)
    results, rows = {}, []
    for name, params in CONDITIONS.items():
        records = {s: build_records(pool, coco, splits, dets, thresholds, namer, person_words, params, s) for s in SPLITS}
        part_rate = float(np.mean(np.concatenate([r["part"] for r in records["test"]])))
        res = E26_TRAIN.evaluate_condition(name, records, fine, noncoco, "coco_mass", "single")
        for crit, r in res.items():
            results[(name, crit)] = r
            rows.append({"condition": name, "criterion": crit, "theta": r["theta_coco"], "part_rate_test": part_rate,
                         "dev_coco_f1": r["dev"]["f1"], "dev_open_f1": r["dev"]["open_f1"], **r["test"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_judge", "summary_test.csv"), index=False)
    cols = ["condition", "criterion", "theta", "part_rate_test", "kept_per_image", "f1", "top1_acc", "open_f1", "sub_hF",
            "sub_naming_acc", "sub_finer_acc", "sub_person_recall", "noncoco_recall", "noncoco_name_acc", "noncoco_fine_acc"]
    print(df[cols].round(3).to_string())
    sig = significance(results)
    print(sig[["b", "criterion", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff",
               "sub_hF_p_value"]].round(3).to_string())
    plot_summary(df)


if __name__ == "__main__":
    train()
