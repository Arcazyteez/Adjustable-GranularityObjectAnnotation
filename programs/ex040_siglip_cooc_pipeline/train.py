"""
ex040：SigLIP との組み合わせと VG の共起の補正を全体の流れ（Qwen なし）で評価する（order_076）．学習は行わない．

- 箱ごとの量（build_records）：METHODS の6つの方法で OWLv2@50 の箱ごとの量を作る（alpha は ex030 のキャッシュそのもの）．
- 式6（judge）：今の採用（o²·m_coco·m_fine·m_nonother，COCO のラベルごとの重複の除去，箱の組ごとの θ）で，θ を dev の open F で選ぶ
  （ex030 の pipeline_judge と同じ．θ の候補は各 N_THETA 個の分位点と −∞）．
- 評価：COCO の F値，hF，open F，80種類以外の物体を囲めた割合と名前も正しい割合．alpha との差を test で画像単位の対応のある
  ブートストラップ（1000回）で検定する．
- 計算時間：箱ごとの特徴の計算時間（切り抜きを含む）を，Alpha-CLIP（ex019 のキャッシュ）と SigLIP SO400M（本実験）で比べる．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, load_instances, load_module, siglip_features
from model import METHODS, SIGLIP_T, context_classes, fine_probs

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA, E19_TRAIN = load_module("ex019")[0], load_module("ex019")[2]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E28_MODEL, E28_TRAIN = load_module("ex028")[1], load_module("ex028")[2]
E29_MODEL = load_module("ex029")[1]
E30_DATA, E30_MODEL, E30_TRAIN = load_module("ex030")
E39_DATA, E39_MODEL, E39_TRAIN = load_module("ex039")
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
TAU = 0.05
RULE = "abstain"
N_THETA = 15
JUDGE = ((2, 1, 1, 1), "coco_label", "split", "open_f1")  # ex030 の open_max
SIGLIP = "SigLIP-SO400M-384"


# ---------------------------------------------------------------------------
# 箱ごとの量
# ---------------------------------------------------------------------------
class Context:
    """箱ごとの量を作るのに共通に使うもの（命名器，π，特徴，共起の回数など）．"""

    def __init__(self, coco, splits):
        """
        Args:
            coco (dict): load_coco の戻り値．
            splits (dict[str, list[int]]): 分割．
        """
        self.coco, self.splits = coco, splits
        pool = E19_TRAIN.EmbedderPool()
        self.namers = E30_TRAIN.load_namers(pool)
        self.namer = self.namers["single"]
        gt = {s: load_module("ex039")[0].load_sets(coco, splits, s) for s in SPLITS}
        self.prior = E30_TRAIN.priors(E30_TRAIN.gt_probs(pool, coco, gt, self.namers))
        self.siglip_namer = E39_TRAIN.model_namer(SIGLIP, self.namer, pool.get(E30_TRAIN.EMB).base)
        self.pw = E30_TRAIN.person_words(self.namer)
        self.th = E28_TRAIN.theta_ref()
        self.coco_names = [n for n, _ in E19_DATA.coco80_vocab()]
        self.C, self.N = E39_DATA.vg_cooccurrence([self.namer.tree["synset"][n] for n in self.namer.word_nodes],
                                                  [s for _, s in E19_DATA.coco80_vocab()])
        self.dets, self.thresholds = E19_TRAIN.load_detections(coco, splits)
        self.alpha_feats = {s: E19_TRAIN.cached_features(pool, coco, E30_TRAIN.EMB, {i: x["boxes"] for i, x in self.dets[("OWLv2", s)].items()},
                                                         f"OWLv2_{s}") for s in SPLITS}
        del pool
        torch.cuda.empty_cache()
        self.siglip_feats = {}

    def boxes(self, split):
        """
        OWLv2@50 の箱（予算50の閾値以上）．

        Args:
            split (str): 分割．

        Returns:
            dict[int, tuple[np.ndarray, np.ndarray]]: 画像ID → (箱（n×4），スコア（n）)．
        """
        d = self.dets[("OWLv2", split)]
        out = {}
        for i in self.splits[split]:
            scores = np.asarray(d[i]["scores"], np.float32)
            n = int((scores >= self.thresholds[E30_TRAIN.BUDGET]).sum())
            out[i] = (np.asarray(d[i]["boxes"][:n], np.float32).reshape(-1, 4), scores[:n])
        return out

    def load_siglip(self):
        """SigLIP SO400M の特徴を求める（キャッシュがあれば読む）．"""
        emb = None
        for s in SPLITS:
            bx = {i: b for i, (b, _) in self.boxes(s).items()}
            path = os.path.join(DATASET_DIR, f"feat_OWLv2_{s}_{SIGLIP}.pt")
            cached = torch.load(path, weights_only=False) if os.path.exists(path) else {}
            if len(cached) < len(bx) and emb is None:
                emb = E39_MODEL.load_embedder(SIGLIP)
            self.siglip_feats[s] = siglip_features(emb, self.coco, bx, s)
        del emb
        torch.cuda.empty_cache()


def image_quantities(ctx, method, i, boxes, scores, split):
    """
    1枚の写真の箱ごとの量．

    Args:
        ctx (Context): 共通のもの．
        method (str): METHODS のいずれか（alpha 以外）．
        i (int): 画像ID．
        boxes (np.ndarray): 箱（n×4）．
        scores (np.ndarray): OWLv2 のスコア（n）．
        split (str): 分割．

    Returns:
        dict: ex030 の quantities_split と同じキーの箱ごとの量．
    """
    n, namer = len(boxes), ctx.namer
    if n == 0:
        q = E30_MODEL.quantities(namer, np.zeros((0, len(namer.word_nodes))), TAU, RULE)
        q.pop("mass")
        return q
    base = method.replace("+cooc", "")
    p_s = ctx.siglip_namer.softmax(ctx.siglip_namer.cosine(ctx.siglip_feats[split][i]["feats"][:n].float()), SIGLIP_T)
    pc = pf = None
    if base in ("alpha", "alpha_siglip"):
        f = ctx.alpha_feats[split][i]["feats"][:n]
        p = {pr: ctx.namers[pr].softmax(ctx.namers[pr].cosine(f), 1.0) for pr in ("single", E30_TRAIN.SPLIT_FINE[0])}
        q0 = E30_MODEL.quantities(namer, p["single"], TAU, "none")
        refs = E28_MODEL.reference_persons(boxes, q0["label"], q0["coco_mass"] * scores, ctx.th)
        pc, pf = E30_TRAIN.split_probs(p, ctx.prior, boxes, refs, ctx.pw)
    else:
        q0 = E30_MODEL.quantities(namer, p_s, TAU, "none")
        refs = E28_MODEL.reference_persons(boxes, q0["label"], q0["coco_mass"] * scores, ctx.th)
    p_s = E30_TRAIN.apply_person(p_s, boxes, refs, ctx.pw)
    if base == "siglip":
        pc = p_s
    qc = E30_MODEL.quantities(namer, pc, TAU, "none")
    classes = context_classes(qc["label"], qc["coco_mass"], scores, ctx.th, ctx.coco_names)
    cq = E39_MODEL.cooc_prior(ctx.C, ctx.N, classes)
    q = E30_MODEL.quantities_split(namer, pc, fine_probs(method, pf, p_s, cq), TAU, RULE)
    q.pop("mass")
    return q


def build_records(ctx, method, split):
    """
    1つの方法の OWLv2@50 の箱ごとの量（DATASET_DIR にキャッシュする．alpha は ex030 のキャッシュ）．

    Args:
        ctx (Context): 共通のもの．
        method (str): METHODS のいずれか．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの箱の量（ex026 の merge_records と同じ形式）．
    """
    if method == "alpha":
        return torch.load(os.path.join(E30_DATA.DATASET_DIR, f"records_split_{RULE}_{split}.pt"), weights_only=False)
    path = os.path.join(DATASET_DIR, f"records_{method}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    out = []
    for i, (boxes, scores) in tqdm(ctx.boxes(split).items(), desc=f"{method} {split}", leave=False):
        gt_boxes, gt_labels = E19_DATA.gt_instances(ctx.coco, i)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores,
                    "det": np.array(["OWLv2"] * len(boxes)), **image_quantities(ctx, method, i, boxes, scores, split)})
    torch.save(out, path)
    return out


# ---------------------------------------------------------------------------
# 式6 と評価
# ---------------------------------------------------------------------------
def judge(method, records, fine, noncoco):
    """
    今の式6 で dev の open F が最大の θ を選び，dev と test の指標を求める（ex030 の pipeline_judge と同じ）．

    Args:
        method (str): 方法．
        records (dict[str, list[dict]]): 分割 → build_records の戻り値．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．

    Returns:
        dict: "theta_coco"，"theta_non"，"dev"，"test"（指標），"counts"（test の計数）．
    """
    exponents, dedup, mode, crit = JUDGE
    E26_TRAIN.N_THETA = N_THETA
    raw = {s: [E29_MODEL.judge_scores(r, exponents, dedup) for r in records[s]] for s in SPLITS}
    d = os.path.join(OUTPUT_DIR, method)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "theta_search_dev.csv")
    curve = pd.read_csv(path) if os.path.exists(path) else E26_TRAIN.theta_search(records["dev"], raw["dev"], noncoco["dev"], mode)
    curve.to_csv(path, index=False)
    b = curve.loc[curve[crit].idxmax()]
    res = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non)}
    for split in SPLITS:
        s = [E26_MODEL.effective_scores(r, x, b.theta_coco, b.theta_non, mode) for r, x in zip(records[split], raw[split])]
        m, counts = E26_TRAIN.test_metrics(records[split], s, fine[split], noncoco[split])
        save_json({"method": method, "split": split, **res, **m}, os.path.join(d, f"metrics_{split}.json"))
        res[split] = m
        if split == "test":
            res["counts"] = counts
    return res


def timing(ctx):
    """
    箱ごとの特徴の計算時間（切り抜きを含む．Alpha-CLIP は ex019 のキャッシュの全ての OWLv2 の箱，SigLIP は OWLv2@50 の箱）．

    Args:
        ctx (Context): 共通のもの．

    Returns:
        pd.DataFrame: "model"，"sec_per_box"，"boxes_per_image"，"sec_per_image"．
    """
    rows = []
    n50 = np.mean([len(b) for s in SPLITS for b, _ in ctx.boxes(s).values()])
    for name, feats in (("AlphaCLIP-ViT-B16", ctx.alpha_feats), (SIGLIP, ctx.siglip_feats)):
        t = sum(v["time"] for s in SPLITS for v in feats[s].values())
        k = sum(len(v["feats"]) for s in SPLITS for v in feats[s].values())
        rows.append({"model": name, "sec_per_box": t / k, "boxes_per_image": n50, "sec_per_image": t / k * n50})
    rows.append({"model": "AlphaCLIP-ViT-B16 + " + SIGLIP, "sec_per_box": rows[0]["sec_per_box"] + rows[1]["sec_per_box"],
                 "boxes_per_image": n50, "sec_per_image": rows[0]["sec_per_image"] + rows[1]["sec_per_image"]})
    return pd.DataFrame(rows)


def plot_summary(df, times, filename="fig_summary.png"):
    """
    test の方法ごとの指標と，1枚あたりの名前付けの計算時間．

    Args:
        df (pd.DataFrame): 方法ごとの指標（test）．
        times (pd.DataFrame): timing の戻り値．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [3, 1]})
    cols = (("f1", "COCO F"), ("open_f1", "open F"), ("sub_hF", "hF"), ("noncoco_recall", "non-COCO covered"),
            ("noncoco_name_acc", "non-COCO name correct"))
    w = 0.8 / len(df)
    for j, (_, r) in enumerate(df.iterrows()):
        axes[0].bar(np.arange(len(cols)) + (j - (len(df) - 1) / 2) * w, [r[c] for c, _ in cols], w, label=r["method"])
    axes[0].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[0].set_title("(a) pipeline without VLM (test)")
    axes[0].legend(fontsize=8, ncol=3)
    axes[1].bar(np.arange(len(times)), times.sec_per_image, color="gray")
    axes[1].set_xticks(np.arange(len(times)), ["Alpha", "SigLIP", "both"])
    axes[1].set_ylabel("sec / image (region features)")
    axes[1].set_title("(b) cost")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    6つの方法の箱ごとの量を作り，式6 で評価し，alpha と比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = load_instances(coco, splits)
    ctx = Context(coco, splits)
    ctx.load_siglip()
    results = {}
    for method in tqdm(METHODS, desc="方法", leave=False):
        recs = {s: build_records(ctx, method, s) for s in SPLITS}
        results[method] = judge(method, recs, fine, noncoco)
    rows = [{"method": m, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
            for m, r in results.items() for s in SPLITS]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    ca = results["alpha"]["counts"]
    sig = pd.DataFrame([{"method": m, **{f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco"], r["counts"]["coco"], "coco").items()},
                         **{f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["open"], r["counts"]["open"], "open").items()},
                         **{f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(ca["sub"], r["counts"]["sub"]).items()}}
                        for m, r in results.items() if m != "alpha"])
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    times = timing(ctx)
    times.to_csv(os.path.join(OUTPUT_DIR, "timing.csv"), index=False)
    cols = ["method", "split", "kept_per_image", "top1_acc", "f1", "open_f1", "sub_hF", "sub_naming_acc", "noncoco_recall",
            "noncoco_name_acc", "noncoco_fine_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["method", "coco_f1_diff", "coco_f1_p_value", "open_f1_diff", "open_f1_p_value", "sub_hF_diff", "sub_hF_p_value"]]
          .round(3).to_string(), flush=True)
    print(times.round(4).to_string(), flush=True)
    plot_summary(df[df.split == "test"].reset_index(drop=True), times)


if __name__ == "__main__":
    train()
