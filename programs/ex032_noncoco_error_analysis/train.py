"""
ex032：80種類以外の物体の名前の間違いの原因の分析（order_067）．学習は行わない．

採用した名前の付け方（ViT-B/16 crop，person を下げる処理 G = 0.1，プロンプトの使い分け，T = 1，τ = 0.05）を，
80種類以外の物体の正解の箱（test 2,687個，dev 2,914個）に適用し，物体ごとに次を求めて保存する（rows_{split}.csv）．
- 出力（枠の扱い none と abstain），出力の種類（ex023 の instance_score），原因（model の cause_of）
- 正解の語が辞書にあるか（ex023 の coverage_kind），細かい名前に使う確率での正解の語の順位と，確率が最大の語
- 出力と正解の共通の上位語の深さ，Wu-Palmer 類似度
- 物体の面積と大きさ（COCO の基準），人の箱の中か（ex027 の part_mask，C = 0.9，A = 0.7），画像の端に接しているか，
  LVIS のカテゴリの頻度，正解の語の枠（ex020 の assign_frame）
集計：原因の内訳，要因ごとの正解率と原因の内訳，正解の語の順位の分布（Top-k に入る割合），よくある取り違えの組，原因ごとの例の画像，
大きい枝の偏り（branch_bias：間違いのうち枠の名前や person を出力した物体で，確率が最大の語がその枝の外にある割合）．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from data import OUTPUT_DIR, lvis_frequency, load_module
from model import CAUSES, CORRECT, TOP_K, cause_of, common_depth, gt_rank, touches_border, wup

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA = load_module("ex020")[0]
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
E24_DATA = load_module("ex024")[0]
E27_DATA, E27_MODEL = load_module("ex027")[:2]
E30_DATA, E30_MODEL, E30_TRAIN = load_module("ex030")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
TAU = 0.05
PART = (0.9, 0.7)
SIZE_BINS = [0, 32 ** 2, 96 ** 2, np.inf]
CAUSE_JA = {"correct": "正しい", "no_answer": "答えなし", "vocab_missing": "辞書に無い", "lost_in_tree": "認識できたが合計で外れた",
            "person_part": "人の持ち物を人と呼んだ", "near_miss": "似た物と取り違えた", "unrecognized": "認識できていない"}


def analyze_split(coco, data, namers, probs, prior, split):
    """
    1つの分割の80種類以外の物体について，物体ごとの量と原因を求める．

    Args:
        coco (dict): load_coco の戻り値．
        data (dict[str, dict]): 分割 → ex024 の load_sets の戻り値．
        namers (dict[str, TreeNamer]): ex030 の命名器．
        probs (dict): ex030 の gt_probs の戻り値．
        prior (dict[str, np.ndarray]): プロンプト → π．
        split (str): 分割．

    Returns:
        pd.DataFrame: 物体ごとの表．
    """
    namer = namers["single"]
    pw = E30_TRAIN.person_words(namer)
    freq = lvis_frequency()
    d = data[split]["noncoco"]
    rows = []
    for i, items in tqdm(d["instances"].items(), desc=f"分析 {split}", leave=False):
        if not items:
            continue
        boxes = d["boxes"][i]
        refs = E27_DATA.person_boxes(data[split], "noncoco", i)
        p = {pr: probs[(pr, split, "noncoco")][i] for pr in ("single", E30_TRAIN.SPLIT_FINE[0])}
        pc, pf = E30_TRAIN.split_probs(p, prior, boxes, refs, pw)
        outs = {rule: E30_MODEL.quantities_split(namer, pc, pf, TAU, rule)["out_sub"] for rule in ("none", "abstain")}
        inside = E27_MODEL.part_mask(boxes, refs, *PART)
        img = coco["images"][i]
        for g, item in enumerate(items):
            rows.append(instance_row(namer, item, g, i, outs, pf[g], inside[g], img, pw, freq))
    return pd.DataFrame(rows)


def instance_row(namer, item, g, image_id, outs, p_fine, inside, img, pw, freq):
    """
    1つの物体の行を作る．

    Args:
        namer (TreeNamer): 命名器．
        item (dict): 正解（"box"，"synset"，"name"）．
        g (int): 正解のインデックス．
        image_id (int): 画像ID．
        outs (dict[str, list[tuple]]): 枠の扱い → 箱ごとの出力．
        p_fine (np.ndarray): 細かい名前に使う確率（W）．
        inside (bool): 人の箱の中か．
        img (dict): COCO の画像の情報（"width"，"height"）．
        pw (np.ndarray): 枠 person の語か（W）．
        freq (dict[str, str]): Synset → LVIS の頻度．

    Returns:
        dict: 物体ごとの量．
    """
    gt = item["synset"]
    pred, label = outs["none"][g]
    pred_abs, _ = outs["abstain"][g]
    top = int(np.argmax(p_fine))
    x0, y0, x1, y1 = item["box"]
    pred_frame = namer.tree["frame"].get(pred) if pred else None
    row = {"image_id": image_id, "gt_index": g, "lvis_name": item["name"], "gt_synset": gt, "gt_frame": E20_DATA.assign_frame(gt),
           "lvis_frequency": freq.get(gt, "?"), "coverage": E23_DATA.coverage_kind(gt),
           "rank": gt_rank(p_fine, namer.index.get(gt)), "top1_word": namer.tree["words"][namer.word_nodes[top]],
           "top1_frame": namer.tree["frame"][namer.word_nodes[top]],
           "top1_prob": float(p_fine[top]), "output": label, "output_synset": pred, "output_frame": pred_frame,
           "status": E23_TRAIN.instance_score(pred, gt)["status"], "status_abstain": E23_TRAIN.instance_score(pred_abs, gt)["status"],
           "common_depth": common_depth(pred, gt), "wup": wup(pred, gt), "area": float((x1 - x0) * (y1 - y0)),
           "inside_person": bool(inside), "border": touches_border(item["box"], img["width"], img["height"]),
           "person_frame": pred_frame == "person"}
    row["size"] = ["small", "medium", "large"][int(np.digitize(row["area"], SIZE_BINS[1:-1]))]
    row["cause"] = cause_of(row)
    row["correct"] = row["status"] in CORRECT
    return row


GENERIC_OUTPUTS = ["device", "person", "container", "clothing", "structure", "implement", "garment", "artifact"]


def branch_bias(df, tree):
    """
    大きい枝の偏りの集計：間違いのうち一般的な語（GENERIC_OUTPUTS）を出力した物体の割合と，そのうち確率が最大の語が
    出力と同じ枠に無い（多くの小さな確率の合計で枝が τ を超えた）割合．枠ごとの語の数も返す．

    Args:
        df (pd.DataFrame): 物体ごとの表．
        tree (dict): ex020 の VG の木．

    Returns:
        dict: "n_errors"，"rate_generic_output"，"rate_top1_outside_branch"，"median_top1_prob_generic"，
              "median_top1_prob_correct"，"frame_sizes"（語の数の多い枠の上位）．
    """
    err = df[~df.correct & (df.status != "none")]
    gen = err[err.output.isin(GENERIC_OUTPUTS)]
    sizes = pd.Series([tree["frame"][n] for n in tree["nodes"] if tree["words"][n]]).value_counts()
    return {"n_errors": int(len(err)), "rate_generic_output": float(len(gen) / max(len(err), 1)),
            "rate_top1_outside_branch": float((gen.top1_frame != gen.output_frame).mean()),
            "median_top1_prob_generic": float(gen.top1_prob.median()), "median_top1_prob_correct": float(df[df.correct].top1_prob.median()),
            "frame_sizes": {k: int(v) for k, v in sizes.head(8).items()}}


def factor_tables(df):
    """
    要因ごとの物体数，正解率，原因の内訳の表を作る．

    Args:
        df (pd.DataFrame): 物体ごとの表（test）．

    Returns:
        pd.DataFrame: 要因 × 値ごとの表．
    """
    out = []
    for factor in ("size", "inside_person", "border", "lvis_frequency", "coverage", "gt_frame"):
        for value, g in df.groupby(factor):
            row = {"factor": factor, "value": str(value), "n": len(g), "name_acc": g.correct.mean()}
            row |= {f"rate_{c}": (g.cause == c).mean() for c in ["correct", *CAUSES]}
            out.append(row)
    return pd.DataFrame(out)


def rank_table(df):
    """
    正解の語が辞書にある物体について，正解の語が Top-k に入る割合（細かい名前に使う確率）．

    Args:
        df (pd.DataFrame): 物体ごとの表．

    Returns:
        pd.DataFrame: k ごとの割合．
    """
    r = df.dropna(subset=["rank"])
    return pd.DataFrame([{"k": k, "n_in_vocab": len(r), "rate_in_topk": float((r["rank"] <= k).mean())} for k in (1, 5, 20, 100)])


def confusion_table(df, n=30):
    """
    よくある取り違えの組（正解の LVIS の名前 → 出力），間違いの物体だけ．

    Args:
        df (pd.DataFrame): 物体ごとの表．
        n (int): 上位の数．

    Returns:
        pd.DataFrame: 組と個数，原因．
    """
    w = df[~df.correct & (df.status != "none")]
    return (w.groupby(["lvis_name", "output"]).agg(n=("cause", "size"), cause=("cause", lambda x: x.value_counts().index[0]))
            .reset_index().sort_values("n", ascending=False).head(n))


def plot_causes(df, factors, filename="fig_causes.png"):
    """
    原因の内訳（全体と大きさ別）と，正解の語の順位の分布の図を保存する．

    Args:
        df (pd.DataFrame): 物体ごとの表（test）．
        factors (pd.DataFrame): factor_tables の戻り値．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    order = ["correct", *CAUSES]
    colors = ["#55A868", "#E6E6E6", "#7F7F7F", "#4C72B0", "#DD8452", "#8172B3", "#C44E52"]
    groups = [("全体", df)] + [(f"大きさ：{v}", df[df["size"] == v]) for v in ("small", "medium", "large")] + \
             [("人の箱の中", df[df.inside_person]), ("人の箱の外", df[~df.inside_person])] + \
             [(f"LVIS 頻度：{v}", df[df.lvis_frequency == v]) for v in ("f", "c", "r")]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [2.2, 1]})
    y = np.arange(len(groups))
    left = np.zeros(len(groups))
    for c, color in zip(order, colors):
        v = np.array([(g.cause == c).mean() for _, g in groups])
        axes[0].barh(y, v, left=left, color=color, label=CAUSE_JA[c])
        for yi, (li, vi) in enumerate(zip(left, v)):
            if vi >= 0.06:
                axes[0].text(li + vi / 2, yi, f"{vi:.0%}", ha="center", va="center", fontsize=8)
        left += v
    axes[0].set_yticks(y, [f"{n}（{len(g)}個）" for n, g in groups])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1)
    axes[0].set_title("80種類以外の物体の名前：原因の内訳（正解の箱，test）")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False)
    r = df.dropna(subset=["rank"])["rank"]
    ks = np.arange(1, 101)
    axes[1].plot(ks, [(r <= k).mean() for k in ks], "k-")
    axes[1].axvline(TOP_K, color="#4C72B0", ls="--", lw=1)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("k（辞書 3,274語の中の順位）")
    axes[1].set_ylabel("正解の語が Top-k に入る割合")
    axes[1].set_title(f"正解の語の順位（辞書にある {len(r)}個）")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=140)
    plt.close(fig)


def draw_examples(coco, data, df, filename="fig_examples.png", per_cause=3, seed=SEED):
    """
    原因ごとの例（test）を並べた図を保存する．

    Args:
        coco (dict): load_coco の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        df (pd.DataFrame): 物体ごとの表（test）．
        filename (str): OUTPUT_DIR 内のファイル名．
        per_cause (int): 原因ごとの例の数．
        seed (int): 例を選ぶ乱数シード．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    rng = np.random.default_rng(seed)
    causes = [c for c in CAUSES if c != "no_answer"]
    fig, axes = plt.subplots(len(causes), per_cause, figsize=(4 * per_cause, 3.6 * len(causes)))
    inst = data["test"]["noncoco"]["instances"]
    for r_i, c in enumerate(causes):
        cand = df[(df.cause == c) & (df.area >= 32 ** 2)].drop_duplicates("lvis_name")
        picks = cand.iloc[rng.permutation(len(cand))[:per_cause]] if len(cand) else cand
        for c_i in range(per_cause):
            ax = axes[r_i, c_i]
            ax.axis("off")
            if c_i >= len(picks):
                continue
            r = picks.iloc[c_i]
            image = E19_DATA.load_image(coco, int(r.image_id))
            x0, y0, x1, y1 = inst[int(r.image_id)][int(r.gt_index)]["box"]
            m = 0.3 * max(x1 - x0, y1 - y0)
            cx0, cy0 = max(0, x0 - m), max(0, y0 - m)
            ax.imshow(image.crop((cx0, cy0, min(image.width, x1 + m), min(image.height, y1 + m))))
            ax.add_patch(plt.Rectangle((x0 - cx0, y0 - cy0), x1 - x0, y1 - y0, fill=False, color="cyan", lw=2))
            rank = "辞書に無い" if np.isnan(r["rank"]) else f"{int(r['rank'])}位"
            ax.set_title(f"{CAUSE_JA[c]}\n正解：{r.lvis_name}（{rank}）\n出力：{r.output}　1位の語：{r.top1_word}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=110)
    plt.close(fig)


def train():
    """
    dev と test の物体ごとの表を作り，test で原因の内訳，要因の表，順位の分布，取り違えの組，図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
    pool = E19_TRAIN.EmbedderPool()
    namers = E30_TRAIN.load_namers(pool)
    probs = E30_TRAIN.gt_probs(pool, coco, data, namers)
    prior = E30_TRAIN.priors(probs)
    dfs = {s: analyze_split(coco, data, namers, probs, prior, s) for s in SPLITS}
    for s, df in dfs.items():
        df.to_csv(os.path.join(OUTPUT_DIR, f"rows_{s}.csv"), index=False)
    df = dfs["test"]
    summary = {"n": len(df), "name_acc": float(df.correct.mean()),
               "name_acc_abstain": float(df.status_abstain.isin(CORRECT).mean()),
               "rate_none_abstain": float((df.status_abstain == "none").mean()),
               **{f"rate_{c}": float((df.cause == c).mean()) for c in ["correct", *CAUSES]},
               "dev": {f"rate_{c}": float((dfs["dev"].cause == c).mean()) for c in ["correct", *CAUSES]}}
    summary["branch_bias"] = branch_bias(df, namers["single"].tree)
    save_json(summary, os.path.join(OUTPUT_DIR, "summary_test.json"))
    factors = factor_tables(df)
    factors.to_csv(os.path.join(OUTPUT_DIR, "table_factors_test.csv"), index=False)
    ranks = rank_table(df)
    ranks.to_csv(os.path.join(OUTPUT_DIR, "table_rank_test.csv"), index=False)
    conf = confusion_table(df)
    conf.to_csv(os.path.join(OUTPUT_DIR, "table_confusions_test.csv"), index=False)
    by_cause = (df[df.cause != "correct"].groupby("cause").lvis_name.agg(lambda x: ", ".join(x.value_counts().index[:8]))
                .rename("frequent_categories").reset_index())
    by_cause.to_csv(os.path.join(OUTPUT_DIR, "table_cause_categories_test.csv"), index=False)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items() if k not in ("dev", "branch_bias")})
    print(summary["branch_bias"])
    print(ranks.round(3).to_string())
    print(factors[["factor", "value", "n", "name_acc", "rate_lost_in_tree", "rate_person_part", "rate_near_miss", "rate_unrecognized"]]
          .round(3).to_string())
    print(conf.head(20).to_string())
    print(by_cause.to_string())
    plot_causes(df, factors)
    draw_examples(coco, data, df)


if __name__ == "__main__":
    train()
