"""
ex034：視覚言語モデル（Qwen2.5-VL-3B-Instruct）に箱の物の名前を答えさせる（order_069）．学習は行わない．

- E1_gt：正解の箱で，入力 MODES（crop：切り抜き，bbox：写真全体と箱の座標）ごとに答えを生成し（DATASET_DIR にキャッシュ），WordNet の Synset に対応付けて評価する．
  対象は80種類以外の物体（ex023 の評価）と，細かい正解を持つ COCO の物体（ex020 の評価）．dev の2つの hF の平均で入力を選ぶ．
  採用した Alpha-CLIP の名前の付け方（ex030 の E3_split_gt の split_abstain）と，画像単位の対応のあるブートストラップで比べる．
- E2_pipeline：採用した組み合わせ（ex030 の split_abstain の箱ごとの量，式6 は open_max，θ は ex030 で選んだ値）で残した箱について，
  細かい名前だけを E1 で選んだ入力の答えに替えて評価する（80種類の名前と残す箱は変えない）．
1つの箱あたりの生成時間も記録する．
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
from model import MODEL_ID, QUESTIONS, VLMNamer, make_input, to_synset

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA = load_module("ex019")[0]
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
E24_DATA = load_module("ex024")[0]
E26_DATA, E26_MODEL, E26_TRAIN = load_module("ex026")
E29_MODEL = load_module("ex029")[1]
E30_DATA = load_module("ex030")[0]
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
SETS = ["coco", "noncoco"]
MODES = ["crop", "bbox"]
ADOPTED_JUDGE = ((2, 1, 1, 1), "coco_label", "split")


def requests(data_split, s):
    """
    名前を聞く箱の一覧（80種類以外の物体は全て，COCO の物体は細かい正解を持つものだけ）．

    Args:
        data_split (dict): ex024 の load_sets の戻り値（1つの分割）．
        s (str): "coco" または "noncoco"．

    Returns:
        list[tuple[int, int, list[float]]]: (画像ID, 正解のインデックス, 箱)．
    """
    d = data_split[s]
    if s == "noncoco":
        return [(i, g, item["box"]) for i, items in d["instances"].items() for g, item in enumerate(items)]
    return [(i, g, d["boxes"][i][g].tolist()) for i, items in d["instances"].items() for g, _, fines in items if fines]


def cached_answers(vlm, coco, reqs, mode, tag):
    """
    箱ごとの答えをキャッシュから読み込み，無ければ生成して保存する．

    Args:
        vlm (VLMNamer | None): 視覚言語モデル（None ならキャッシュだけを読む）．
        coco (dict): load_coco の戻り値．
        reqs (list[tuple]): requests の戻り値．
        mode (str): 入力の種類．
        tag (str): キャッシュの名前．

    Returns:
        tuple[dict[str, str], float]: "画像ID:インデックス" → 答え，1つの箱あたりの生成時間（秒）．
    """
    path = os.path.join(DATASET_DIR, f"answers_{mode}_{tag}.json")
    if os.path.exists(path):
        c = json.load(open(path))
        return c["answers"], c["sec_per_box"]
    by_image = {}
    for i, g, box in reqs:
        by_image.setdefault(i, []).append((g, box))
    answers, start = {}, time.perf_counter()
    for i, items in tqdm(by_image.items(), desc=f"VLM {mode} {tag}", leave=False):
        image = E19_DATA.load_image(coco, i)
        inputs = [make_input(image, box, mode) for _, box in items]
        texts = vlm.answer([x[0] for x in inputs], [x[1] for x in inputs])
        answers.update({f"{i}:{g}": t for (g, _), t in zip(items, texts)})
    sec = (time.perf_counter() - start) / max(len(reqs), 1)
    os.makedirs(DATASET_DIR, exist_ok=True)
    json.dump({"answers": answers, "sec_per_box": sec, "model": MODEL_ID, "question": QUESTIONS[mode]}, open(path, "w"), indent=1,
              ensure_ascii=False)
    return answers, sec


def evaluate_answers(data_split, s, answers, vocab):
    """
    答えを Synset に対応付けて評価する．

    Args:
        data_split (dict): load_sets の戻り値（1つの分割）．
        s (str): "coco" または "noncoco"．
        answers (dict[str, str]): cached_answers の答え．
        vocab (frozenset[str]): 優先する Synset 名の集合．

    Returns:
        tuple[dict, np.ndarray, list[dict], float]: 指標，画像ごとの計数，物体ごとの結果，対応付けられなかった割合．
    """
    d = data_split[s]
    mapped = {k: (to_synset(t, vocab), t) for k, t in answers.items()}
    unmapped = float(np.mean([v[0] is None for v in mapped.values()])) if mapped else float("nan")
    if s == "noncoco":
        outs = {i: {g: mapped[f"{i}:{g}"] for g in range(len(items))} for i, items in d["instances"].items()}
        m, c, r = E23_TRAIN.evaluate(d["instances"], outs, keep_rows=True)
    else:
        outs = {i: [mapped.get(f"{i}:{g}", (None, "")) for g in range(len(b))] for i, b in d["boxes"].items()}
        regions = {"assign": {i: {g: g for g in range(len(b))} for i, b in d["boxes"].items()}}
        m, c, r = E20_TRAIN.evaluate(d["instances"], regions, outs, keep_rows=True)
    return m, c, r, unmapped


def run_gt(vlm, coco, data, vocab):
    """
    E1_gt：2つの入力の答えを生成・評価し，dev で入力を選び，採用した Alpha-CLIP の名前の付け方と比べる．

    Args:
        vlm (VLMNamer): 視覚言語モデル．
        coco (dict): load_coco の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        vocab (frozenset[str]): 優先する Synset 名の集合．

    Returns:
        str: dev で選んだ入力．
    """
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_gt"), exist_ok=True)
    rows, counts = [], {}
    for mode, split in itertools.product(MODES, SPLITS):
        per_set, secs = {}, []
        for s in SETS:
            ans, sec = cached_answers(vlm, coco, requests(data[split], s), mode, f"{split}_{s}")
            m, c, r, unmapped = evaluate_answers(data[split], s, ans, vocab)
            per_set[s] = m | {"unmapped": unmapped}
            secs.append(sec)
            d = os.path.join(OUTPUT_DIR, "E1_gt", mode, str(SEED))
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, f"counts_{s}_{split}.npy"), c)
            pd.DataFrame(r).to_csv(os.path.join(d, f"rows_{s}_{split}.csv"), index=False)
            if split == "test":
                counts[(mode, s)] = c
        rows.append({"mode": mode, "split": split, "sec_per_box": float(np.mean(secs)),
                     **{f"coco_{k}": per_set["coco"][k] for k in ("hF", "naming_acc", "finer_acc", "rate_none", "unmapped")},
                     **{f"noncoco_{k}": per_set["noncoco"][k] for k in ("hF", "name_acc", "fine_acc", "exact_acc", "rate_wrong",
                                                                           "rate_none", "unmapped")},
                     "avg_hF": (per_set["coco"]["hF"] + per_set["noncoco"]["hF"]) / 2})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "summary.csv"), index=False)
    best = df[df.split == "dev"].sort_values("avg_hF", ascending=False).iloc[0]["mode"]
    save_json({"selected_mode": best}, os.path.join(OUTPUT_DIR, "E1_gt", "selected.json"))
    base = os.path.join(E30_DATA.OUTPUT_DIR, "E3_split_gt")
    sig = []
    for ref, mode, s in itertools.product(("split_abstain", "split"), MODES, SETS):
        a = np.load(os.path.join(base, ref, str(SEED), f"counts_{s}_test.npy"))
        sig.append({"a": f"Alpha-CLIP_{ref}", "b": f"VLM_{mode}", "set": s, **E20_TRAIN.paired_bootstrap_hf(a, counts[(mode, s)])})
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "paired_bootstrap_test.csv"), index=False)
    print(df.round(3).to_string())
    print("選んだ入力：", best)
    print(sig[["a", "b", "set", "diff", "p_value"]].round(3).to_string())
    return best


def adopted_records_and_scores(split):
    """
    採用した組み合わせの箱ごとの量と，選んだ θ で残す箱のスコア（0 以上を残す）．

    Args:
        split (str): 分割．

    Returns:
        tuple[list[dict], list[np.ndarray], dict]: 箱ごとの量，スコア，θ．
    """
    recs = torch.load(os.path.join(E30_DATA.DATASET_DIR, f"records_split_abstain_{split}.pt"), weights_only=False)
    m = json.load(open(os.path.join(E30_DATA.OUTPUT_DIR, "E2_pipeline", "split_abstain_open_max", "test", str(SEED), "metrics.json")))
    exponents, dedup, mode = ADOPTED_JUDGE
    scores = [E26_MODEL.effective_scores(r, E29_MODEL.judge_scores(r, exponents, dedup), m["theta_coco"], m["theta_non"], mode)
              for r in recs]
    return recs, scores, {"theta_coco": m["theta_coco"], "theta_non": m["theta_non"]}


def run_pipeline(vlm, coco, splits, mode, vocab):
    """
    E2_pipeline：採用した組み合わせで残した箱の細かい名前だけを視覚言語モデルの答えに替えて，test で評価し比べる．

    Args:
        vlm (VLMNamer): 視覚言語モデル．
        coco (dict): load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．
        mode (str): E1 で選んだ入力．
        vocab (frozenset[str]): 優先する Synset 名の集合．
    """
    os.makedirs(os.path.join(OUTPUT_DIR, "E2_pipeline"), exist_ok=True)
    fine, noncoco = load_instances(coco, splits)
    recs, scores, theta = adopted_records_and_scores("test")
    reqs = [(r["image_id"], k, r["boxes"][k].tolist()) for r, s in zip(recs, scores) for k in np.where(s >= 0)[0]]
    ans, sec = cached_answers(vlm, coco, reqs, mode, "pipeline_test")
    coco_syn = frozenset(E20_DATA.class_synsets().values())
    new = []
    for r, s in zip(recs, scores):
        out_sub = list(r["out_sub"])
        for k in np.where(s >= 0)[0]:
            text = ans[f"{r['image_id']}:{k}"]
            out_sub[k] = (to_synset(text, vocab), text)
        new.append(r | {"out_sub": out_sub, "coco_name": np.array([E26_MODEL.is_coco_name(x, coco_syn) for x, _ in out_sub], bool)})
    base_m, base_c = E26_TRAIN.test_metrics(recs, scores, fine["test"], noncoco["test"])
    vlm_m, vlm_c = E26_TRAIN.test_metrics(new, scores, fine["test"], noncoco["test"])
    df = pd.DataFrame([{"naming": "Alpha-CLIP（採用）", **base_m}, {"naming": f"VLM_{mode}", **vlm_m}])
    df.to_csv(os.path.join(OUTPUT_DIR, "E2_pipeline", "summary_test.csv"), index=False)
    sig = {**{f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(base_c["open"], vlm_c["open"], "open").items()},
           **{f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(base_c["sub"], vlm_c["sub"]).items()}}
    save_json(sig | theta | {"n_boxes": len(reqs), "sec_per_box": sec}, os.path.join(OUTPUT_DIR, "E2_pipeline", "paired_bootstrap_test.json"))
    cols = ["naming", "kept_per_image", "f1", "top1_acc", "open_f1", "open_recall_noncoco", "sub_hF", "sub_naming_acc", "sub_finer_acc",
            "noncoco_recall", "noncoco_name_acc", "noncoco_fine_acc"]
    print(df[cols].round(3).to_string())
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sig.items()})


def plot_summary(filename="fig_summary.png"):
    """
    E1 の test の結果を，採用した Alpha-CLIP の名前の付け方と並べた図を保存する．

    Args:
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    vlm = pd.read_csv(os.path.join(OUTPUT_DIR, "E1_gt", "summary.csv"))
    vlm = vlm[vlm.split == "test"].set_index("mode")
    alpha = pd.read_csv(os.path.join(E30_DATA.OUTPUT_DIR, "E3_split_gt", "summary.csv"))
    alpha = alpha[alpha.split == "test"].set_index("name")
    items = [("coco_hF", "COCO：hF"), ("coco_naming_acc", "COCO：命名の正解率"), ("noncoco_hF", "80種類以外：hF"),
             ("noncoco_name_acc", "80種類以外：名前の正解率"), ("noncoco_fine_acc", "80種類以外：正解以上に細かい")]
    names = [("Alpha-CLIP（採用）", alpha.loc["split_abstain"]), ("Alpha-CLIP（答えなしにしない）", alpha.loc["split"]),
             ("VLM crop", vlm.loc["crop"]), ("VLM bbox", vlm.loc["bbox"])]
    fig, axes = plt.subplots(1, len(items), figsize=(20, 4.5))
    colors = ["#C00000", "#E39B9B", "#4C72B0", "#55A868"]
    for ax, (col, title) in zip(axes, items):
        ax.bar(range(len(names)), [r[col] for _, r in names], color=colors)
        ax.set_xticks(range(len(names)), [n for n, _ in names], rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        for x, (_, r) in enumerate(names):
            ax.text(x, r[col] + 0.005, f"{r[col]:.3f}", ha="center", fontsize=8)
    fig.suptitle("ex034：視覚言語モデル（Qwen2.5-VL-3B）と Alpha-CLIP の名前の付け方（正解の箱，test）")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=140)
    plt.close(fig)


def train():
    """
    E1 と E2 を実行し，図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
    vocab = E23_DATA.tree_synsets()
    vlm = VLMNamer()
    mode = run_gt(vlm, coco, data, vocab)
    run_pipeline(vlm, coco, splits, mode, vocab)
    plot_summary()


if __name__ == "__main__":
    train()
