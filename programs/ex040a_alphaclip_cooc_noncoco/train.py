"""
ex040a：Alpha-CLIP だけで，共起の補正を80種類以外の名前の箱に限る（order_077）．学習は行わない．

- 箱ごとの量（build_records）：ex040 と同じ Alpha-CLIP の量の作り方で，補正前の細かい名前が80種類の枝の外にある箱だけ
  p_fine を共起で補正する（λ は LAMBDAS）．
- 比べる方法：alpha（今の提案，ex030 のキャッシュ），alpha+cooc（全ての箱を補正，ex040 のキャッシュ），
  alpha+cooc_non_l{λ}（本実験）．
- 式6 と評価：ex040 の judge と同じ（θ を dev の open F で選ぶ）．alpha との差を test で画像単位の対応のある
  ブートストラップ（1000回）で検定する．λ は dev の open F で選ぶ（全ての λ の結果も保存する）．

実験条件の履歴：
- order_077：LAMBDAS = [0.25, 0.5, 1.0]，τ = 0.05，枠の名前は答えなし，OWLv2@50，式6 は ex030 の open_max．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, load_module
from model import LAMBDAS, gated_fine_probs, method_name

E17_MODEL = load_module("ex017")[1]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_TRAIN = load_module("ex026")[2]
E28_MODEL = load_module("ex028")[1]
E30_MODEL, E30_TRAIN = load_module("ex030")[1], load_module("ex030")[2]
E39_MODEL = load_module("ex039")[1]
E40_DATA, E40_MODEL, E40_TRAIN = load_module("ex040")
E40_TRAIN.OUTPUT_DIR = OUTPUT_DIR  # judge の結果を本実験の出力先に保存する
save_json = load_module("ex017")[2].save_json

SEED = 0
SPLITS = E40_TRAIN.SPLITS
TAU, RULE = E40_TRAIN.TAU, E40_TRAIN.RULE
BASE_METHODS = ["alpha", "alpha+cooc"]


def image_quantities(ctx, lam, i, boxes, scores, split):
    """
    1枚の写真の箱ごとの量（80種類以外の名前の箱だけ p_fine を共起で補正する）．

    Args:
        ctx: ex040 の Context．
        lam (float): λ．
        i (int): 画像ID．
        boxes (np.ndarray): 箱（n×4）．
        scores (np.ndarray): OWLv2 のスコア（n）．
        split (str): 分割．

    Returns:
        dict: ex030 の quantities_split と同じキーの箱ごとの量と，"gated"（補正した箱か，K，bool）．
    """
    n, namer = len(boxes), ctx.namer
    if n == 0:
        q = E30_MODEL.quantities(namer, np.zeros((0, len(namer.word_nodes))), TAU, RULE)
        q.pop("mass")
        return q | {"gated": np.zeros(0, bool)}
    f = ctx.alpha_feats[split][i]["feats"][:n]
    p = {pr: ctx.namers[pr].softmax(ctx.namers[pr].cosine(f), 1.0) for pr in ("single", E30_TRAIN.SPLIT_FINE[0])}
    q0 = E30_MODEL.quantities(namer, p["single"], TAU, "none")
    refs = E28_MODEL.reference_persons(boxes, q0["label"], q0["coco_mass"] * scores, ctx.th)
    pc, pf = E30_TRAIN.split_probs(p, ctx.prior, boxes, refs, ctx.pw)
    before = E30_MODEL.quantities_split(namer, pc, pf, TAU, RULE)
    classes = E40_MODEL.context_classes(before["label"], before["coco_mass"], scores, ctx.th, ctx.coco_names)
    cq = E39_MODEL.cooc_prior(ctx.C, ctx.N, classes)
    q = E30_MODEL.quantities_split(namer, pc, gated_fine_probs(pf, cq, lam, before["coco_name"]), TAU, RULE)
    q.pop("mass")
    return q | {"gated": ~before["coco_name"]}


def build_records(ctx, lam, split):
    """
    1つの λ の OWLv2@50 の箱ごとの量（DATASET_DIR にキャッシュする）．

    Args:
        ctx: ex040 の Context．
        lam (float): λ．
        split (str): 分割．

    Returns:
        tuple[list[dict], float]: 画像ごとの箱の量（ex026 の merge_records と同じ形式），補正した箱の割合．
    """
    path = os.path.join(DATASET_DIR, f"records_{method_name(lam)}_{split}.pt")
    if os.path.exists(path):
        out = torch.load(path, weights_only=False)
        return out, gated_ratio(out)
    out = []
    for i, (boxes, scores) in tqdm(ctx.boxes(split).items(), desc=f"λ={lam} {split}", leave=False):
        gt_boxes, gt_labels = E19_DATA.gt_instances(ctx.coco, i)
        q = image_quantities(ctx, lam, i, boxes, scores, split)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores,
                    "det": np.array(["OWLv2"] * len(boxes)), **q})
    os.makedirs(DATASET_DIR, exist_ok=True)
    torch.save(out, path)
    return out, gated_ratio(out)


def gated_ratio(records):
    """
    補正した箱（補正前の細かい名前が80種類の枝の外）の割合．

    Args:
        records (list[dict]): build_records の画像ごとの箱の量．

    Returns:
        float: 割合．
    """
    g = np.concatenate([np.asarray(r["gated"], bool) for r in records])
    return float(g.mean()) if len(g) else 0.0


def significance(results):
    """
    alpha との差の検定（test，画像単位の対応のあるブートストラップ）．

    Args:
        results (dict[str, dict]): 方法 → ex040 の judge の戻り値．

    Returns:
        pd.DataFrame: 方法ごとの COCO の F値，open F，hF の差と p 値．
    """
    ca = results["alpha"]["counts"]
    rows = []
    for m, r in results.items():
        if m == "alpha":
            continue
        row = {"method": m}
        row |= {f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco"], r["counts"]["coco"], "coco").items()}
        row |= {f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["open"], r["counts"]["open"], "open").items()}
        row |= {f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(ca["sub"], r["counts"]["sub"]).items()}
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(df, chosen, filename="fig_summary.png"):
    """
    test の方法ごとの指標（左）と，λ ごとの dev の open F と hF（右）．

    Args:
        df (pd.DataFrame): 方法ごと・分割ごとの指標．
        chosen (str): dev の open F で選んだ方法．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [3, 1.3]})
    test = df[df.split == "test"].reset_index(drop=True)
    cols = (("f1", "COCO F"), ("open_f1", "open F"), ("sub_hF", "hF"), ("noncoco_recall", "non-COCO covered"),
            ("noncoco_name_acc", "non-COCO name correct"))
    w = 0.8 / len(test)
    for j, (_, r) in enumerate(test.iterrows()):
        label = r["method"] + (" (chosen)" if r["method"] == chosen else "")
        axes[0].bar(np.arange(len(cols)) + (j - (len(test) - 1) / 2) * w, [r[c] for c, _ in cols], w, label=label)
    axes[0].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[0].set_title("(a) Alpha-CLIP only, pipeline without VLM (test)")
    axes[0].legend(fontsize=8, ncol=2)
    dev = df[(df.split == "dev") & df.method.str.contains("_non_")]
    lams = [float(m.split("_l")[-1]) for m in dev.method]
    axes[1].plot(lams, dev.open_f1, "o-", label="open F")
    axes[1].plot(lams, dev.sub_hF, "s-", label="hF")
    ref = df[(df.split == "dev") & (df.method == "alpha")].iloc[0]
    axes[1].axhline(ref.open_f1, color="C0", ls=":", lw=1)
    axes[1].axhline(ref.sub_hF, color="C1", ls=":", lw=1)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("λ (dotted: alpha)")
    axes[1].set_title("(b) λ on dev")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    alpha，alpha+cooc，80種類以外の名前の箱だけ補正する方法（λ ごと）を式6 で評価し，alpha と比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    ctx = E40_TRAIN.Context(coco, splits)
    results, gated = {}, {}
    for method in BASE_METHODS:
        recs = {s: E40_TRAIN.build_records(ctx, method, s) for s in SPLITS}
        results[method] = E40_TRAIN.judge(method, recs, fine, noncoco)
    for lam in tqdm(LAMBDAS, desc="λ", leave=False):
        m = method_name(lam)
        built = {s: build_records(ctx, lam, s) for s in SPLITS}
        gated[m] = {s: g for s, (_, g) in built.items()}
        results[m] = E40_TRAIN.judge(m, {s: r for s, (r, _) in built.items()}, fine, noncoco)
        save_json({"method": m, "lambda": lam, "tau": TAU, "rule": RULE, "gated_ratio": gated[m]},
                  os.path.join(OUTPUT_DIR, m, "config.json"))
    rows = [{"method": m, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"],
             "gated_ratio": gated.get(m, {}).get(s, np.nan), **r[s]} for m, r in results.items() for s in SPLITS]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    dev = df[(df.split == "dev") & df.method.str.contains("_non_")]
    chosen = dev.loc[dev.open_f1.idxmax(), "method"]
    save_json({"chosen_by_dev_open_f1": chosen}, os.path.join(OUTPUT_DIR, "chosen.json"))
    sig = significance(results)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    cols = ["method", "split", "gated_ratio", "kept_per_image", "f1", "open_f1", "sub_hF", "sub_naming_acc", "noncoco_recall",
            "noncoco_name_acc", "noncoco_fine_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print("dev の open F で選んだ方法:", chosen, flush=True)
    print(sig[["method", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff", "sub_hF_p_value"]]
          .round(3).to_string(), flush=True)
    plot_summary(df, chosen)


if __name__ == "__main__":
    train()
