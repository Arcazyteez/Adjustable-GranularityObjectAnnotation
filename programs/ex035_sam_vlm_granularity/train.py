"""
ex035：SAM のマスクを使った視覚言語モデルの名前，物の意味を優先する語義の対応付け，τ による細かさの調整，式6 の必要性（order_070）．
学習は行わない．80種類の名前（式5）は採用した組み合わせのまま．

- E1_gt：正解の箱で，視覚言語モデル（Qwen2.5-VL-3B）の入力 MODES（bbox：ex034 の答えを使う，bbox_mask，crop_mask）×
  語義の対応付け MAPPINGS（old：ex034 の to_synset，new：物の意味を優先し WordNet の順で最初の語義，
  alpha：物の意味の候補から Alpha-CLIP で語義を選ぶ．初回の実行では new を alpha の方法にしていたが，まれな語義を選んで COCO の物体の
  hF が大きく下がったため，WordNet の順を使う new を加えた）を，τ = 0 で評価する．
- E2_tau：E1 で dev が最良の入力と new の対応付けで，τ（TAUS）を変えた結果を求め，dev の2つの hF の平均で τ を選ぶ．
- E3_judge：全体の流れで，式6 の3通り（none：重複の除去だけ，adopted：採用した式6，sam：物らしさに SAM の形の確信度を掛けた式6．
  θ は dev の open F で選ぶ）を，Alpha-CLIP の名前（採用した組み合わせ）で比べる．
- E4_pipeline：dev の open F が良い方の式6（adopted か sam）で残した箱の細かい名前を，E1・E2 で選んだ入力・対応付け・τ で付け，
  採用した組み合わせ（Alpha-CLIP）と ex034（bbox，old，τ = 0）と比べる（test）．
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

from data import DATASET_DIR, OUTPUT_DIR, load_instances, load_module
from model import PathGranularity, SamMasker, SenseChooser, first_object_sense, make_input_mask

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
E24_DATA = load_module("ex024")[0]
E26_DATA, E26_MODEL, E26_TRAIN = load_module("ex026")
E28_TRAIN = load_module("ex028")[2]
E28_MODEL = load_module("ex028")[1]
E29_MODEL = load_module("ex029")[1]
E30_DATA, E30_MODEL, E30_TRAIN = load_module("ex030")
E33_TRAIN = load_module("ex033")[2]
E34_DATA, E34_MODEL, E34_TRAIN = load_module("ex034")
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
SETS = ["coco", "noncoco"]
MODES = ["bbox", "bbox_mask", "crop_mask"]
MAPPINGS = ["old", "new", "alpha"]
TAUS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
EMB = "AlphaCLIP-ViT-B16_crop"
JUDGE = ((2, 1, 1, 1), "coco_label", "split")
N_THETA = 15


# ---------------------------------------------------------------------------
# 答えの生成（視覚言語モデル + SAM）
# ---------------------------------------------------------------------------
def answers_path(mode, tag):
    """
    答えのキャッシュのパス（bbox は ex034 のキャッシュ）．

    Args:
        mode (str): 入力．
        tag (str): キャッシュの名前．

    Returns:
        str: パス．
    """
    base = E34_DATA.DATASET_DIR if mode == "bbox" else DATASET_DIR
    return os.path.join(base, f"answers_{mode}_{tag}.json")


def cached_answers(vlm, sam, coco, reqs, mode, tag):
    """
    箱ごとの答えをキャッシュから読み込み，無ければ SAM のマスクを使って生成して保存する．

    Args:
        vlm: ex034 の VLMNamer（None ならキャッシュだけを読む）．
        sam (SamMasker | None): SAM．
        coco (dict): load_coco の戻り値．
        reqs (list[tuple]): (画像ID, インデックス, 箱) のリスト．
        mode (str): 入力．
        tag (str): キャッシュの名前．

    Returns:
        dict[str, str]: "画像ID:インデックス" → 答え．
    """
    path = answers_path(mode, tag)
    if os.path.exists(path):
        return json.load(open(path))["answers"]
    by_image = {}
    for i, g, box in reqs:
        by_image.setdefault(i, []).append((g, box))
    answers, start = {}, time.perf_counter()
    for i, items in tqdm(by_image.items(), desc=f"VLM {mode} {tag}", leave=False):
        image = E19_DATA.load_image(coco, i)
        if mode == "bbox":
            inputs = [E34_MODEL.make_input(image, box, "bbox") for _, box in items]
        else:
            masks, _ = sam.masks(image, np.array([box for _, box in items]))
            inputs = [make_input_mask(image, box, m, mode) for (_, box), m in zip(items, masks)]
        texts = vlm.answer([x[0] for x in inputs], [x[1] for x in inputs])
        answers.update({f"{i}:{g}": t for (g, _), t in zip(items, texts)})
    sec = (time.perf_counter() - start) / max(len(reqs), 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"answers": answers, "sec_per_box": sec, "mode": mode}, open(path, "w"), indent=1, ensure_ascii=False)
    return answers


def cached_sam_scores(sam, coco, dets, thresholds, splits, split):
    """
    OWLv2@50 の全ての箱の SAM の形の確信度（キャッシュする）．

    Args:
        sam (SamMasker | None): SAM．
        coco (dict): load_coco の戻り値．
        dets (dict): ex019 の load_detections の戻り値．
        thresholds (dict[int, float]): 予算 → OWLv2 の閾値．
        splits (dict[str, list[int]]): 分割．
        split (str): 分割．

    Returns:
        dict[int, np.ndarray]: 画像ID → 確信度（K）．
    """
    path = os.path.join(DATASET_DIR, f"sam_scores_OWLv2_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    d = dets[("OWLv2", split)]
    out = {}
    for i in tqdm(splits[split], desc=f"SAM {split}", leave=False):
        n = int((np.asarray(d[i]["scores"]) >= thresholds[50]).sum())
        out[i] = sam.masks(E19_DATA.load_image(coco, i), np.asarray(d[i]["boxes"][:n]), keep_masks=False)[1]
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save(out, path)
    return out


# ---------------------------------------------------------------------------
# 正解の箱
# ---------------------------------------------------------------------------
def gt_context(pool, coco, data):
    """
    正解の箱の Alpha-CLIP の特徴と，細かい名前に使う確率（ex033 の fine_probs）を求める．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．

    Returns:
        tuple[dict, dict, TreeNamer]: (分割, 集合) → 画像ID → 特徴，ex033 の fine_probs の戻り値，命名器．
    """
    feats = {}
    for split in SPLITS:
        f = E19_TRAIN.cached_features(pool, coco, EMB, data[split]["coco"]["boxes"], f"gt_{split}")
        feats[(split, "coco")] = {i: f[i]["feats"] for i in data[split]["coco"]["boxes"]}
        feats[(split, "noncoco")] = E23_TRAIN.cached_gt_features(pool, coco, EMB, data[split]["noncoco"]["boxes"], split)
    namers = E30_TRAIN.load_namers(pool)
    probs = E30_TRAIN.gt_probs(pool, coco, data, namers)
    pp = E33_TRAIN.fine_probs(namers, probs, E30_TRAIN.priors(probs), data)
    return feats, pp, namers["single"]


def map_answers(answers, mapping, chooser, feats, vocab):
    """
    答えを Synset に対応付ける．

    Args:
        answers (dict[str, str]): 答え．
        mapping (str): "old"，"new"，"alpha"．
        chooser (SenseChooser): 語義の選択．
        feats (dict[int, torch.Tensor]): 画像ID → 箱の特徴（K×D）．
        vocab (frozenset[str]): old で優先する Synset 名の集合．

    Returns:
        dict[str, str | None]: "画像ID:インデックス" → Synset 名．
    """
    out = {}
    for key, text in answers.items():
        i, g = (int(x) for x in key.split(":"))
        if mapping == "old":
            out[key] = E34_MODEL.to_synset(text, vocab)
        elif mapping == "new":
            out[key] = first_object_sense(text)
        else:
            out[key] = chooser.choose(text, feats[i][g])
    return out


def evaluate_outputs(data_split, s, synsets, answers, gran=None, pf=None, tau=0, keep=False):
    """
    対応付けた Synset（と τ による細かさの調整）を評価する．

    Args:
        data_split (dict): load_sets の戻り値（1つの分割）．
        s (str): "coco" または "noncoco"．
        synsets (dict[str, str | None]): map_answers の戻り値．
        answers (dict[str, str]): 答え（表示用）．
        gran (PathGranularity | None): τ による調整（None なら答えの語義のまま）．
        pf (dict[int, tuple] | None): 画像ID → (p_coarse, p_fine)．
        tau (float): τ．
        keep (bool): 物体ごとの結果を返すかどうか．

    Returns:
        tuple[dict, np.ndarray, list[dict]]: 指標，画像ごとの計数，物体ごとの結果．
    """
    d = data_split[s]

    def out(i, g):
        key = f"{i}:{g}"
        if key not in synsets:
            return (None, "")
        syn = synsets[key] if gran is None else gran.choose(synsets[key], pf[i][1][g], tau)
        return (syn, answers[key])
    if s == "noncoco":
        outs = {i: {g: out(i, g) for g in range(len(items))} for i, items in d["instances"].items()}
        return E23_TRAIN.evaluate(d["instances"], outs, keep_rows=keep)
    outs = {i: [out(i, g) for g in range(len(b))] for i, b in d["boxes"].items()}
    regions = {"assign": {i: {g: g for g in range(len(b))} for i, b in d["boxes"].items()}}
    return E20_TRAIN.evaluate(d["instances"], regions, outs, keep_rows=keep)


def row_of(per_set, **extra):
    """
    集合ごとの指標を1行にする．

    Args:
        per_set (dict[str, dict]): 集合 → 指標．
        **extra: 追加の列．

    Returns:
        dict: 行．
    """
    return {**extra, **{f"coco_{k}": per_set["coco"][k] for k in ("hF", "naming_acc", "finer_acc", "rate_none")},
            **{f"noncoco_{k}": per_set["noncoco"][k] for k in ("hF", "name_acc", "fine_acc", "exact_acc", "rate_wrong", "rate_none")},
            "avg_hF": (per_set["coco"]["hF"] + per_set["noncoco"]["hF"]) / 2}


def run_gt(data, answers, feats, pp, namer, chooser, vocab):
    """
    E1_gt と E2_tau．

    Args:
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        answers (dict): (入力, 分割, 集合) → 答え．
        feats (dict): (分割, 集合) → 画像ID → 特徴．
        pp (dict): (分割, 集合) → 画像ID → (p_coarse, p_fine)．
        namer (TreeNamer): 命名器．
        chooser (SenseChooser): 語義の選択．
        vocab (frozenset[str]): old で優先する Synset 名の集合．

    Returns:
        tuple[str, float]: 選んだ入力と τ．
    """
    for e in ("E1_gt", "E2_tau"):
        os.makedirs(os.path.join(OUTPUT_DIR, e), exist_ok=True)
    rows, counts = [], {}
    syns = {}
    for mode, mapping, split in itertools.product(MODES, MAPPINGS, SPLITS):
        per_set = {}
        for s in SETS:
            syns[(mode, mapping, split, s)] = map_answers(answers[(mode, split, s)], mapping, chooser, feats[(split, s)], vocab)
            m, c, r = evaluate_outputs(data[split], s, syns[(mode, mapping, split, s)], answers[(mode, split, s)], keep=True)
            per_set[s] = m
            if split == "test":
                counts[(mode, mapping, s)] = c
                pd.DataFrame(r).to_csv(os.path.join(OUTPUT_DIR, "E1_gt", f"rows_{mode}_{mapping}_{s}_test.csv"), index=False)
        rows.append(row_of(per_set, mode=mode, mapping=mapping, split=split))
    e1 = pd.DataFrame(rows)
    e1.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "summary.csv"), index=False)
    dev = e1[(e1.split == "dev") & (e1.mapping == "new")]
    mode = dev.loc[dev.avg_hF.idxmax(), "mode"]
    sig = [{"a": "bbox_old", "b": f"{m}_{mp}", "set": s, **E20_TRAIN.paired_bootstrap_hf(counts[("bbox", "old", s)], counts[(m, mp, s)])}
           for m, mp in itertools.product(MODES, MAPPINGS) if (m, mp) != ("bbox", "old") for s in SETS]
    pd.DataFrame(sig).to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "paired_bootstrap_test.csv"), index=False)
    print(e1.round(3).to_string())
    print(pd.DataFrame(sig)[["b", "set", "diff", "p_value"]].round(3).to_string())
    # E2：τ
    gran = PathGranularity(namer)
    trows = []
    for tau, split in itertools.product(TAUS, SPLITS):
        per_set = {s: evaluate_outputs(data[split], s, syns[(mode, "new", split, s)], answers[(mode, split, s)], gran,
                                       pp[(split, s)], tau)[0] for s in SETS}
        trows.append(row_of(per_set, mode=mode, tau=tau, split=split))
    e2 = pd.DataFrame(trows)
    e2.to_csv(os.path.join(OUTPUT_DIR, "E2_tau", "summary.csv"), index=False)
    dv = e2[e2.split == "dev"]
    tau = float(dv.loc[dv.avg_hF.idxmax(), "tau"])
    save_json({"mode": mode, "mapping": "new", "tau": tau}, os.path.join(OUTPUT_DIR, "E2_tau", "selected.json"))
    print(e2.round(3).to_string())
    print("選んだ入力：", mode, "τ：", tau)
    plot_tau(e2[e2.split == "test"], mode)
    return mode, tau


def plot_tau(t, mode, filename="fig_tau.png"):
    """
    τ を変えたときの test の指標（hF と細かさ）の図を保存する．

    Args:
        t (pd.DataFrame): E2 の test の表．
        mode (str): 入力．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(t))
    for ax, s, items in ((axes[0], "COCO の物体", [("coco_hF", "hF"), ("coco_naming_acc", "命名の正解率"), ("coco_finer_acc", "細かくて正しい")]),
                         (axes[1], "80種類以外の物体", [("noncoco_hF", "hF"), ("noncoco_name_acc", "名前の正解率"),
                                                   ("noncoco_fine_acc", "正解以上に細かい")])):
        for col, label in items:
            ax.plot(x, t[col], "-o", label=label)
        ax.set_xticks(x, [f"{v:g}" for v in t.tau])
        ax.set_xlabel("τ")
        ax.set_title(f"{s}（正解の箱，test，入力 {mode}）")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 全体の流れ
# ---------------------------------------------------------------------------
def judge_scores(records, sam_scores, variant, theta=None):
    """
    式6 の判定のスコア（0 以上を残す）．

    Args:
        records (list[dict]): 採用した組み合わせの箱ごとの量．
        sam_scores (dict[int, np.ndarray]): 画像ID → SAM の形の確信度．
        variant (str): "none"，"adopted"，"sam"．
        theta (dict | None): "theta_coco"，"theta_non"（none では使わない）．

    Returns:
        list[np.ndarray]: 画像ごとのスコア．
    """
    exponents, dedup, mode = JUDGE
    out = []
    for r in records:
        s = E29_MODEL.combined_score(r, exponents)
        if variant == "sam":
            s = s * np.clip(sam_scores[r["image_id"]], 0, None)
        keep = E29_MODEL.E21_MODEL.dedup_mask(r["boxes"], E29_MODEL.dedup_groups(r, dedup), s, "nms_contain")
        s = np.where(keep, s, -np.inf)
        if variant == "none":
            out.append(np.where(np.isfinite(s), 1.0, -np.inf))
        else:
            out.append(E26_MODEL.effective_scores(r, s, theta["theta_coco"], theta["theta_non"], mode))
    return out


def run_judges(records, sam_scores, fine, noncoco):
    """
    E3_judge：式6 の3通りを Alpha-CLIP の名前で比べる．

    Args:
        records (dict[str, list[dict]]): 分割 → 採用した組み合わせの箱ごとの量．
        sam_scores (dict[str, dict]): 分割 → SAM の形の確信度．
        fine (dict): 分割 → fine_instances の戻り値．
        noncoco (dict): 分割 → noncoco_instances の戻り値．

    Returns:
        tuple[dict, str]: 式6 → θ，dev の open F が良い方（"adopted" か "sam"）．
    """
    os.makedirs(os.path.join(OUTPUT_DIR, "E3_judge"), exist_ok=True)
    m = json.load(open(os.path.join(E30_DATA.OUTPUT_DIR, "E2_pipeline", "split_abstain_open_max", "test", str(SEED), "metrics.json")))
    thetas = {"none": None, "adopted": {"theta_coco": m["theta_coco"], "theta_non": m["theta_non"]}}
    E26_TRAIN.N_THETA = N_THETA
    raw = []
    for r in records["dev"]:
        s = E29_MODEL.combined_score(r, JUDGE[0]) * np.clip(sam_scores["dev"][r["image_id"]], 0, None)
        keep = E29_MODEL.E21_MODEL.dedup_mask(r["boxes"], E29_MODEL.dedup_groups(r, JUDGE[1]), s, "nms_contain")
        raw.append(np.where(keep, s, -np.inf))
    curve = E26_TRAIN.theta_search(records["dev"], raw, noncoco["dev"], "split")
    curve.to_csv(os.path.join(OUTPUT_DIR, "E3_judge", "theta_search_sam_dev.csv"), index=False)
    b = curve.loc[curve.open_f1.idxmax()]
    thetas["sam"] = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non)}
    rows, counts = [], {}
    for variant, split in itertools.product(thetas, SPLITS):
        s = judge_scores(records[split], sam_scores[split], variant, thetas[variant])
        mt, c = E26_TRAIN.test_metrics(records[split], s, fine[split], noncoco[split])
        rows.append({"judge": variant, "split": split, **mt})
        if split == "test":
            counts[variant] = c
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E3_judge", "summary.csv"), index=False)
    sig = [{"b": v, **{f"coco_f1_{k}": x for k, x in E26_TRAIN.paired_bootstrap_f(counts["adopted"]["coco"], counts[v]["coco"], "coco").items()},
            **{f"open_f1_{k}": x for k, x in E26_TRAIN.paired_bootstrap_f(counts["adopted"]["open"], counts[v]["open"], "open").items()}}
           for v in ("none", "sam")]
    pd.DataFrame(sig).to_csv(os.path.join(OUTPUT_DIR, "E3_judge", "paired_bootstrap_test.csv"), index=False)
    save_json(thetas, os.path.join(OUTPUT_DIR, "E3_judge", "thetas.json"))
    cols = ["judge", "split", "kept_per_image", "precision", "recall", "f1", "open_precision", "open_f1", "sub_hF", "noncoco_recall",
            "noncoco_name_acc"]
    print(df[cols].round(3).to_string())
    print(pd.DataFrame(sig)[["b", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value"]].round(3).to_string())
    dev = df[df.split == "dev"].set_index("judge")
    return thetas, ("sam" if dev.loc["sam", "open_f1"] > dev.loc["adopted", "open_f1"] else "adopted")


def pipeline_fine_probs(namers, prior, records, owl_feats):
    """
    採用した組み合わせの OWLv2 の箱の，細かい名前に使う確率（ex030 の split_probs．person を下げる処理を含む）．

    Args:
        namers (dict[str, TreeNamer]): ex030 の命名器．
        prior (dict[str, np.ndarray]): プロンプト → π．
        records (list[dict]): 箱ごとの量．
        owl_feats (dict): 画像ID → {"feats"}．

    Returns:
        dict[int, np.ndarray]: 画像ID → p_fine（K×W）．
    """
    namer = namers["single"]
    pw = E30_TRAIN.person_words(namer)
    th = E28_TRAIN.theta_ref()
    out = {}
    for r in records:
        n = len(r["boxes"])
        if n == 0:
            out[r["image_id"]] = np.zeros((0, len(namer.word_nodes)))
            continue
        f = owl_feats[r["image_id"]]["feats"][:n]
        p = {pr: namers[pr].softmax(namers[pr].cosine(f), 1.0) for pr in ("single", E30_TRAIN.SPLIT_FINE[0])}
        q0 = E30_MODEL.quantities(namer, p["single"], 0.05, "none")
        refs = E28_MODEL.reference_persons(r["boxes"], q0["label"], q0["coco_mass"] * r["det_scores"], th)
        out[r["image_id"]] = E30_TRAIN.split_probs(p, prior, r["boxes"], refs, pw)[1]
    return out


def renamed(records, scores, answers, synsets, gran, pfs, tau):
    """
    残した箱の細かい名前を，答え（と τ による調整）に替えた箱ごとの量．

    Args:
        records (list[dict]): 箱ごとの量．
        scores (list[np.ndarray]): 判定のスコア．
        answers (dict[str, str]): 答え．
        synsets (dict[str, str | None]): 対応付けた Synset．
        gran (PathGranularity | None): τ による調整．
        pfs (dict[int, np.ndarray] | None): 画像ID → p_fine．
        tau (float): τ．

    Returns:
        list[dict]: 箱ごとの量．
    """
    coco = frozenset(E20_DATA.class_synsets().values())
    out = []
    for r, s in zip(records, scores):
        sub = list(r["out_sub"])
        for k in np.where(s >= 0)[0]:
            key = f"{r['image_id']}:{k}"
            syn = synsets[key] if gran is None else gran.choose(synsets[key], pfs[r["image_id"]][k], tau)
            sub[k] = (syn, answers[key])
        out.append(r | {"out_sub": sub, "coco_name": np.array([E26_MODEL.is_coco_name(x, coco) for x, _ in sub], bool)})
    return out


def run_final(vlm, sam, coco, splits, records, sam_scores, thetas, judge, mode, tau, namers, prior, chooser, vocab, pool, fine, noncoco):
    """
    E4_pipeline：選んだ式6・入力・対応付け・τ の全体の流れを，採用した組み合わせと ex034 と比べる（test）．

    Args:
        vlm: ex034 の VLMNamer．
        sam (SamMasker): SAM．
        coco (dict): load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        records (dict[str, list[dict]]): 分割 → 箱ごとの量．
        sam_scores (dict[str, dict]): 分割 → SAM の形の確信度．
        thetas (dict): 式6 → θ．
        judge (str): 選んだ式6．
        mode (str): 選んだ入力．
        tau (float): 選んだ τ．
        namers (dict[str, TreeNamer]): ex030 の命名器．
        prior (dict[str, np.ndarray]): プロンプト → π．
        chooser (SenseChooser): 語義の選択．
        vocab (frozenset[str]): old で優先する Synset 名の集合．
        pool: ex019 の EmbedderPool．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．
    """
    os.makedirs(os.path.join(OUTPUT_DIR, "E4_pipeline"), exist_ok=True)
    recs = records["test"]
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    owl = E19_TRAIN.cached_features(pool, coco, EMB, {i: x["boxes"] for i, x in dets[("OWLv2", "test")].items()}, "OWLv2_test")
    owl_feats = {i: v["feats"] for i, v in owl.items()}
    pfs = pipeline_fine_probs(namers, prior, recs, owl)
    gran = PathGranularity(namers["single"])
    results = {}
    s_adopted = judge_scores(recs, sam_scores["test"], "adopted", thetas["adopted"])
    results["Alpha-CLIP（採用）"] = E26_TRAIN.test_metrics(recs, s_adopted, fine["test"], noncoco["test"])
    a34 = json.load(open(os.path.join(E34_DATA.DATASET_DIR, "answers_bbox_pipeline_test.json")))["answers"]
    syn34 = {k: E34_MODEL.to_synset(t, vocab) for k, t in a34.items()}
    results["ex034（bbox，old，τ = 0）"] = E26_TRAIN.test_metrics(renamed(recs, s_adopted, a34, syn34, None, None, 0), s_adopted,
                                                               fine["test"], noncoco["test"])
    s = judge_scores(recs, sam_scores["test"], judge, thetas[judge])
    reqs = [(r["image_id"], k, r["boxes"][k].tolist()) for r, x in zip(recs, s) for k in np.where(x >= 0)[0]]
    ans = a34 if (mode == "bbox" and judge == "adopted") else cached_answers(vlm, sam, coco, reqs, mode, f"pipeline_{judge}_test")
    syn = map_answers(ans, "new", chooser, owl_feats, vocab)
    main = f"提案（{judge}，{mode}，new，τ = {tau:g}，dev で選択）"
    results[main] = E26_TRAIN.test_metrics(renamed(recs, s, ans, syn, gran, pfs, tau), s, fine["test"], noncoco["test"])
    for t in sorted({0.0, 0.02, 0.05} - {tau}):
        results[f"参考：τ = {t:g}（細かさを変えた場合）"] = E26_TRAIN.test_metrics(renamed(recs, s, ans, syn, gran, pfs, t), s,
                                                                         fine["test"], noncoco["test"])
    df = pd.DataFrame([{"method": k, **v[0]} for k, v in results.items()])
    df.to_csv(os.path.join(OUTPUT_DIR, "E4_pipeline", "summary_test.csv"), index=False)
    names = list(results)
    sig = []
    for a in names[:2]:
        ca, cb = results[a][1], results[main][1]
        sig.append({"a": a, "b": main, **{f"coco_f1_{k}": x for k, x in E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco").items()},
                    **{f"open_f1_{k}": x for k, x in E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open").items()},
                    **{f"sub_hF_{k}": x for k, x in E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"]).items()}})
    pd.DataFrame(sig).to_csv(os.path.join(OUTPUT_DIR, "E4_pipeline", "paired_bootstrap_test.csv"), index=False)
    cols = ["method", "kept_per_image", "f1", "open_f1", "open_recall_noncoco", "sub_hF", "sub_naming_acc", "sub_finer_acc",
            "noncoco_recall", "noncoco_name_acc", "noncoco_fine_acc"]
    print(df[cols].round(3).to_string())
    print(pd.DataFrame(sig)[["a", "b", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff",
                             "sub_hF_p_value"]].round(3).to_string())


def train():
    """
    答えと SAM の確信度を求め，E1〜E4 を実行する．GPU のメモリのため，視覚言語モデルと Alpha-CLIP は同時に載せない．
    """
    E17_MODEL.set_seed(SEED)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
    vocab = E23_DATA.tree_synsets()
    fine, noncoco = load_instances(coco, splits)
    dets, thresholds = E19_TRAIN.load_detections(coco, splits)
    vlm, sam = E34_MODEL.VLMNamer(), SamMasker()
    answers = {(m, sp, s): cached_answers(vlm, sam, coco, E34_TRAIN.requests(data[sp], s), m, f"{sp}_{s}")
               for m, sp, s in itertools.product(MODES, SPLITS, SETS)}
    sam_scores = {sp: cached_sam_scores(sam, coco, dets, thresholds, splits, sp) for sp in SPLITS}
    del vlm
    torch.cuda.empty_cache()
    pool = E19_TRAIN.EmbedderPool()
    feats, pp, namer = gt_context(pool, coco, data)
    chooser = SenseChooser(pool.get(EMB))
    mode, tau = run_gt(data, answers, feats, pp, namer, chooser, vocab)
    records = {sp: torch.load(os.path.join(E30_DATA.DATASET_DIR, f"records_split_abstain_{sp}.pt"), weights_only=False) for sp in SPLITS}
    thetas, judge = run_judges(records, sam_scores, fine, noncoco)
    namers = E30_TRAIN.load_namers(pool)
    probs = E30_TRAIN.gt_probs(pool, coco, data, namers)
    prior = E30_TRAIN.priors(probs)
    vlm = E34_MODEL.VLMNamer()
    run_final(vlm, sam, coco, splits, records, sam_scores, thetas, judge, mode, tau, namers, prior, chooser, vocab, pool, fine, noncoco)


if __name__ == "__main__":
    train()
