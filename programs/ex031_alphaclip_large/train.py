"""
ex031：Alpha-CLIP ViT-L/14 で，採用した組み合わせ（order_066）を評価する．学習は行わない．

採用した組み合わせ：OWLv2@50，Alpha-CLIP crop，person を下げる処理（G = 0.1），T = 1，τ = 0.05，
プロンプトの使い分け（80種類の名前は1つのプロンプト，細かい名前は templates_synonyms と η = 0.25 の補正），枠の名前は答えなし，
式6 は open_max（o^2 m^coco m^fine m^nonother，θ 2つ，dev の open F で選ぶ）．
評価と保存は ex030 の関数（gt_condition，split_gt_condition，pipeline_judge）をそのまま使い，特徴と命名器だけを ViT-L/14 に替える
（ex030 の保存先 OUTPUT_DIR を ex031 に替える）．
- 正解の箱（E1_gt）：base（1つのプロンプト，補正なし，枠の扱いなし）と split_abstain（採用した名前の付け方）
- 全体の流れ（E2_pipeline）：split_abstain × 式6 {open_max（採用），current（参考）}
- 比較：ex030 の ViT-B/16 の同じ条件（正解の箱は E3_split_gt と E1_gt，全体の流れは E2_pipeline）と，画像単位の対応のあるブートストラップで検定する
- 語の偏りの補正の平均確率 π は ViT-L/14 の dev の正解の箱で求め，人の箱とみなす θ_ref は ViT-L/14 の base の名前の付け方で
  今の式6（current）を dev の COCO の F値で選んだ θ とする
特徴の計算時間（1枚あたり）を記録する．
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, load_instances, load_module
from model import NAME, AlphaCLIPL14, region_features

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E24_DATA = load_module("ex024")[0]
E26_TRAIN = load_module("ex026")[2]
E28_MODEL = load_module("ex028")[1]
E30_DATA, E30_MODEL, E30_TRAIN = load_module("ex030")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
SETS = ["coco", "noncoco"]
BUDGET = 50
TAU = 0.05
ADOPTED_RULE = "abstain"


def cached_features(embedder, coco, boxes_by_image, tag):
    """
    ViT-L/14 の箱ごとの特徴をキャッシュから読み込み，無ければ計算して保存する．1枚あたりの計算時間も保存する．

    Args:
        embedder (AlphaCLIPL14): 埋め込みモデル．
        coco (dict): load_coco の戻り値．
        boxes_by_image (dict[int, np.ndarray]): 画像ID → 箱（K×4）．
        tag (str): キャッシュの名前（例："gt_dev"，"noncoco_test"，"OWLv2_dev"）．

    Returns:
        dict[int, torch.Tensor]: 画像ID → 特徴（K×D）．
    """
    path = os.path.join(DATASET_DIR, f"feat_{tag}_{NAME}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)["feats"]
    out, times = {}, {}
    for i, boxes in tqdm(boxes_by_image.items(), desc=f"feat {tag}", leave=False):
        image = E19_DATA.load_image(coco, i)
        out[i], times[i] = E19_TRAIN.timed(lambda: region_features(embedder, image, boxes))
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save({"feats": out, "time": times}, path)
    return out


def load_namers(embedder):
    """
    プロンプトごとの命名器（ViT-L/14 の文章エンコーダ．語の文の特徴は DATASET_DIR にキャッシュする）．

    Args:
        embedder (AlphaCLIPL14): 埋め込みモデル．

    Returns:
        dict[str, TreeNamer]: プロンプト → 命名器．
    """
    tree = E20_DATA.build_tree()
    coco = [s for _, s in E19_DATA.coco80_vocab()]
    out = {}
    for prompt in E30_MODEL.PROMPTS:
        namer = E20_MODEL.TreeNamer(embedder, tree, coco)
        path = os.path.join(DATASET_DIR, f"text_{prompt}_{NAME}.pt")
        if not os.path.exists(path):
            os.makedirs(DATASET_DIR, exist_ok=True)
            torch.save(E30_MODEL.text_features_ensemble(embedder, tree, namer.word_nodes, prompt), path)
        namer.text = torch.load(path)
        out[prompt] = namer
    return out


def gt_probs(embedder, coco, data, namers):
    """
    正解の箱の語の確率（T = 1，補正の前）を，(プロンプト, 分割, 集合) ごとに求める（ex030 の gt_probs と同じ形式）．

    Args:
        embedder (AlphaCLIPL14): 埋め込みモデル．
        coco (dict): load_coco の戻り値．
        data (dict[str, dict]): 分割 → ex024 の load_sets の戻り値．
        namers (dict[str, TreeNamer]): 命名器．

    Returns:
        dict: (プロンプト, 分割, 集合) → 画像ID → 確率（K×W）．
    """
    feats = {(split, s): cached_features(embedder, coco, data[split][s]["boxes"], f"{'gt' if s == 'coco' else 'noncoco'}_{split}")
             for split in SPLITS for s in SETS}
    out = {}
    for prompt, namer in namers.items():
        for key, f in feats.items():
            out[(prompt, *key)] = {i: namer.softmax(namer.cosine(x), 1.0) if len(x) else np.zeros((0, len(namer.word_nodes)))
                                   for i, x in f.items()}
    return out


def pipeline_records(namers, prior, feats, dets, thresholds, splits, coco, split, mode, theta_ref):
    """
    OWLv2@50 の箱ごとの量を求める（ex030 の pipeline_records，split_pipeline_records と同じ計算を ViT-L/14 の特徴で行う）．

    Args:
        namers (dict[str, TreeNamer]): 命名器．
        prior (dict[str, np.ndarray]): プロンプト → π．
        feats (dict[int, torch.Tensor]): 画像ID → OWLv2 の箱の特徴．
        dets (dict): ex019 の load_detections の戻り値．
        thresholds (dict[int, float]): 予算 → OWLv2 の閾値．
        splits (dict[str, list[int]]): 分割．
        coco (dict): load_coco の戻り値．
        split (str): 分割．
        mode (str): "base"（1つのプロンプト，person を下げる処理なし）または "split_abstain"（採用した名前の付け方）．
        theta_ref (float | None): 人の箱とみなす θ（"split_abstain" で使う）．

    Returns:
        list[dict]: 画像ごとの箱の量（ex026 の merge_records と同じ形式）．
    """
    path = os.path.join(DATASET_DIR, f"records_{mode}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    namer = namers["single"]
    pw = E30_TRAIN.person_words(namer)
    d = dets[("OWLv2", split)]
    out = []
    for i in tqdm(splits[split], desc=f"{mode} {split}", leave=False):
        scores = np.asarray(d[i]["scores"], np.float32)
        n = int((scores >= thresholds[BUDGET]).sum())
        boxes = np.asarray(d[i]["boxes"][:n], np.float32).reshape(-1, 4)
        f = feats[i][:n]
        p = {pr: namers[pr].softmax(namers[pr].cosine(f), 1.0) if n else np.zeros((0, len(namer.word_nodes)))
             for pr in ("single", E30_TRAIN.SPLIT_FINE[0])}
        if mode == "base" or n == 0:
            q = E30_MODEL.quantities(namer, p["single"], TAU, "none")
        else:
            q0 = E30_MODEL.quantities(namer, p["single"], TAU, "none")
            refs = E28_MODEL.reference_persons(boxes, q0["label"], q0["coco_mass"] * scores[:n], theta_ref)
            pc, pf = E30_TRAIN.split_probs(p, prior, boxes, refs, pw)
            q = E30_MODEL.quantities_split(namer, pc, pf, TAU, ADOPTED_RULE)
        q.pop("mass")
        gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores[:n],
                    "det": np.array(["OWLv2"] * n), **q})
    torch.save(out, path)
    return out


def load_b16_counts():
    """
    ex030 の ViT-B/16 の採用した組み合わせの test の計数を読み込む（検定用）．

    Returns:
        dict: "gt_base"，"gt_split_abstain"（集合 → N×3），"pipe_open_max"，"pipe_current"（種類 → 計数）．
    """
    base = E30_DATA.OUTPUT_DIR
    gt = lambda name, s, sub: np.load(os.path.join(base, sub, name, str(SEED), f"counts_{s}_test.npy"))   # noqa: E731
    pipe = lambda j: {k: np.load(os.path.join(base, "E2_pipeline", f"split_abstain_{j}", "test", str(SEED), f"counts_{k}.npy"))  # noqa: E731
                      for k in ("coco", "sub", "open")}
    return {"gt_base": {s: gt("single_eta0_none", s, "E1_gt") for s in SETS},
            "gt_split_abstain": {s: gt("split_abstain", s, "E3_split_gt") for s in SETS},
            "pipe_open_max": pipe("open_max"), "pipe_current": pipe("current")}


def feature_time():
    """
    特徴の計算時間（1枚あたりの平均秒）を，ViT-L/14 と ViT-B/16（ex019 のキャッシュ）で比べる（OWLv2 の箱，test）．

    Returns:
        dict: "L14_sec_per_image"，"B16_sec_per_image"．
    """
    l14 = torch.load(os.path.join(DATASET_DIR, f"feat_OWLv2_test_{NAME}.pt"), weights_only=False)["time"]
    b16 = torch.load(os.path.join(E19_DATA.DATASET_DIR, "feat_OWLv2_test_AlphaCLIP-ViT-B16_crop.pt"), weights_only=False)
    return {"L14_sec_per_image": float(np.mean(list(l14.values()))), "B16_sec_per_image": float(np.mean([v["time"] for v in b16.values()]))}


def train():
    """
    ViT-L/14 の特徴を求め，正解の箱と全体の流れで採用した組み合わせを評価し，ViT-B/16 と比べる．
    """
    E17_MODEL.set_seed(SEED)
    E30_TRAIN.OUTPUT_DIR = OUTPUT_DIR      # ex030 の関数の保存先を ex031 に替える
    for e in ("E1_gt", "E3_split_gt", "E2_pipeline"):
        os.makedirs(os.path.join(OUTPUT_DIR, e), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
    embedder = AlphaCLIPL14()
    namers = load_namers(embedder)
    probs = gt_probs(embedder, coco, data, namers)
    prior = E30_TRAIN.priors(probs)
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    owl = {s: cached_features(embedder, coco, {i: x["boxes"][:int((np.asarray(x["scores"]) >= thresholds[BUDGET]).sum())]
                                                for i, x in dets[("OWLv2", s)].items()}, f"OWLv2_{s}") for s in SPLITS}
    del embedder
    torch.cuda.empty_cache()
    # 正解の箱
    b16 = load_b16_counts()
    rows, counts = [], {}
    r, counts["base"] = E30_TRAIN.gt_condition(namers, probs, prior, data, E30_TRAIN.BASE, keep=True)
    rows += [x | {"name": "L14_base"} for x in r]
    r, counts["split_abstain"] = E30_TRAIN.split_gt_condition(namers["single"], probs, prior, data, "split_abstain", ADOPTED_RULE)
    rows += [x | {"name": "L14_split_abstain"} for x in r]
    gt = pd.DataFrame(rows)
    gt.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "summary.csv"), index=False)
    sig = [{"a": f"B16_{n}", "b": f"L14_{n}", "set": s, **E20_TRAIN.paired_bootstrap_hf(b16[f"gt_{n}"][s], counts[n][s])}
           for n in ("base", "split_abstain") for s in SETS]
    # 全体の流れ
    fine, noncoco = load_instances(coco, splits)
    base_recs = {s: pipeline_records(namers, prior, owl[s], dets, thresholds, splits, coco, s, "base", None) for s in SPLITS}
    theta_ref = E30_TRAIN.pipeline_judge("L14_base", base_recs, fine, noncoco, "current")["theta_coco"]
    recs = {s: pipeline_records(namers, prior, owl[s], dets, thresholds, splits, coco, s, "split_abstain", theta_ref) for s in SPLITS}
    prows = []
    for judge in ("open_max", "current"):
        res = E30_TRAIN.pipeline_judge("L14_split_abstain", recs, fine, noncoco, judge)
        prows.append({"model": "L14", "judge": judge, "theta_coco": res["theta_coco"], "theta_non": res["theta_non"], **res["test"]})
        a, b = b16[f"pipe_{judge}"], res["counts"]
        sig.append({"a": f"B16_pipeline_{judge}", "b": f"L14_pipeline_{judge}", "set": "pipeline",
                    **{f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["coco"], b["coco"], "coco").items()},
                    **{f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(a["open"], b["open"], "open").items()},
                    **E20_TRAIN.paired_bootstrap_hf(a["sub"], b["sub"])})
    b16_pipe = pd.read_csv(os.path.join(E30_DATA.OUTPUT_DIR, "E4_split_pipeline", "summary_test.csv"))
    b16_pipe = b16_pipe[b16_pipe.naming == "split_abstain"].assign(model="B16")
    pipe = pd.concat([b16_pipe, pd.DataFrame(prows)], ignore_index=True)
    pipe.to_csv(os.path.join(OUTPUT_DIR, "E2_pipeline", "summary_test.csv"), index=False)
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    times = feature_time() | {"theta_ref": theta_ref}
    save_json(times, os.path.join(OUTPUT_DIR, "time_and_theta_ref.json"))
    cols = ["name", "split", "avg_hF", "coco_hF", "coco_naming_acc", "coco_finer_acc", "class_acc", "noncoco_hF", "noncoco_name_acc",
            "noncoco_fine_acc", "noncoco_rate_wrong"]
    print(gt[gt.split == "test"][cols].round(3).to_string())
    cols = ["model", "judge", "kept_per_image", "f1", "top1_acc", "open_f1", "sub_hF", "sub_naming_acc", "sub_finer_acc",
            "sub_person_recall", "noncoco_recall", "noncoco_name_acc", "noncoco_fine_acc"]
    print(pipe[cols].round(3).to_string())
    print(sig.round(3).to_string())
    print(json.dumps(times, ensure_ascii=False))


if __name__ == "__main__":
    train()
