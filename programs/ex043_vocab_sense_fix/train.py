"""
ex043：語の木の語義を直して今の提案を評価し直す（order_083）．学習は行わない．

1. data の build_fixed_tree で語義を直した木を作る（直した語の一覧は sense_changes.csv）．
2. 直した木で，語の文の特徴（ex030 の load_namers），語の偏りの補正（ex030 の priors），VG の共起の表（ex039 の
   vg_cooccurrence）を作り直す（キャッシュは本実験の DATASET_DIR）．箱と Alpha-CLIP の特徴は今までのもの．
3. 今の提案（ex040a：共起の補正を80種類以外の名前の箱に限る，λ = 0.25）と，共起の補正なし（λ = 0）の箱ごとの量を作る．
4. 式6 の θ を dev の open F で選び（N_THETA = 15），ex040d と同じ指標（COCO F80 を含む）で評価する．
   直す前の同じ方法（ex040a の結果）との差を test で画像単位の対応のあるブートストラップ（1000回）で検定する．

実験条件の履歴：
- order_083：規則 coco，plant_food，lvis（VETO 25語），λ = 0（補正なし）と 0.25（今の提案），N_THETA = 15．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, build_fixed_tree, load_module

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA, E19_TRAIN = load_module("ex019")[0], load_module("ex019")[2]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E28_TRAIN = load_module("ex028")[2]
E29_MODEL = load_module("ex029")[1]
E30_DATA, E30_TRAIN = load_module("ex030")[0], load_module("ex030")[2]
E39_DATA = load_module("ex039")[0]
E40_DATA, E40_TRAIN = load_module("ex040")[0], load_module("ex040")[2]
E40A_DATA, E40A_MODEL, E40A_TRAIN = load_module("ex040a")
E40D_MODEL = load_module("ex040d")[1]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
N_THETA = 15
EXPONENTS, DEDUP, MODE = E40_TRAIN.JUDGE[0], E40_TRAIN.JUDGE[1], E40_TRAIN.JUDGE[2]
NEW = {"fixed_alpha": 0.0, "fixed_adopted": 0.25}                    # 直した木の方法 → λ
OLD = {"old_alpha": "alpha", "old_adopted": E40D_MODEL.ADOPTED}      # 直す前の方法 → ex040a の方法の名前
PAIRS = [("old_alpha", "fixed_alpha"), ("old_adopted", "fixed_adopted")]


class Context:
    """直した木で箱ごとの量を作るのに使うもの（ex040a の image_quantities が使う属性を持つ）．"""

    def __init__(self, coco, splits, tree):
        """
        Args:
            coco (dict): load_coco の戻り値．
            splits (dict[str, list[int]]): 分割．
            tree (dict): 語義を直した木．
        """
        self.coco, self.splits = coco, splits
        E30_TRAIN.E20_DATA.build_tree = lambda: tree     # ex030 の load_namers に直した木を使わせる
        E30_TRAIN.DATASET_DIR = DATASET_DIR             # 語の文の特徴のキャッシュを本実験に置く
        E39_DATA.DATASET_DIR = DATASET_DIR              # VG の共起の表のキャッシュを本実験に置く
        pool = E19_TRAIN.EmbedderPool()
        self.namers = E30_TRAIN.load_namers(pool)
        self.namer = self.namers["single"]
        gt = {s: E39_DATA.load_sets(coco, splits, s) for s in SPLITS}
        self.prior = E30_TRAIN.priors(E30_TRAIN.gt_probs(pool, coco, gt, self.namers))
        self.pw = E30_TRAIN.person_words(self.namer)
        self.th = E28_TRAIN.theta_ref()
        self.coco_names = [n for n, _ in E19_DATA.coco80_vocab()]
        self.C, self.N = E39_DATA.vg_cooccurrence([tree["synset"][n] for n in self.namer.word_nodes],
                                                  [s for _, s in E19_DATA.coco80_vocab()])
        self.dets, self.thresholds = E19_TRAIN.load_detections(coco, splits)
        self.alpha_feats = {s: E19_TRAIN.cached_features(pool, coco, E30_TRAIN.EMB, {i: x["boxes"] for i, x in self.dets[("OWLv2", s)].items()},
                                                         f"OWLv2_{s}") for s in SPLITS}
        del pool
        torch.cuda.empty_cache()

    def boxes(self, split):
        """
        OWLv2@50 の箱（ex040 の Context.boxes と同じ）．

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


def build_records(ctx, name, lam, split):
    """
    直した木の箱ごとの量（ex040a の image_quantities．DATASET_DIR にキャッシュする）．

    Args:
        ctx (Context): 直した木の共通のもの．
        name (str): 方法の名前．
        lam (float): λ（0 なら共起の補正なし）．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの箱の量．
    """
    path = os.path.join(DATASET_DIR, f"records_{name}_{split}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    out = []
    for i, (boxes, scores) in tqdm(ctx.boxes(split).items(), desc=f"{name} {split}", leave=False):
        gt_boxes, gt_labels = E19_DATA.gt_instances(ctx.coco, i)
        q = E40A_TRAIN.image_quantities(ctx, lam, i, boxes, scores, split)
        out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores,
                    "det": np.array(["OWLv2"] * len(boxes)), **q})
    torch.save(out, path)
    return out


def old_records(method, split):
    """
    直す前の箱ごとの量（alpha は ex030，今の提案は ex040a のキャッシュ）．

    Args:
        method (str): ex040a の方法の名前．
        split (str): 分割．

    Returns:
        list[dict]: 画像ごとの箱の量．
    """
    if method == "alpha":
        return torch.load(os.path.join(E30_DATA.DATASET_DIR, f"records_split_{E40_TRAIN.RULE}_{split}.pt"), weights_only=False)
    return torch.load(os.path.join(E40A_DATA.DATASET_DIR, f"records_{method}_{split}.pt"), weights_only=False)


def evaluate(name, records, fine, noncoco, curve_path):
    """
    θ を dev の open F で選び（curve_path に θ の探索結果が無ければ求める），dev と test の指標を求める．

    Args:
        name (str): 方法の名前（保存先）．
        records (dict[str, list[dict]]): 分割 → 箱の量．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．
        curve_path (str): dev の θ の探索結果の CSV．

    Returns:
        dict: "theta_coco"，"theta_non"，"dev"，"test"（指標），"counts"（test の計数）．
    """
    d = os.path.join(OUTPUT_DIR, name)
    os.makedirs(d, exist_ok=True)
    raw = {s: [E29_MODEL.judge_scores(r, EXPONENTS, DEDUP) for r in records[s]] for s in SPLITS}
    if os.path.exists(curve_path):
        curve = pd.read_csv(curve_path)
    else:
        E26_TRAIN.N_THETA = N_THETA
        curve = E26_TRAIN.theta_search(records["dev"], raw["dev"], noncoco["dev"], MODE)
        curve.to_csv(curve_path, index=False)
    b = curve.loc[curve.open_f1.idxmax()]
    res = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non)}
    for split in SPLITS:
        s = [E26_MODEL.effective_scores(r, x, b.theta_coco, b.theta_non, MODE) for r, x in zip(records[split], raw[split])]
        m, counts = E26_TRAIN.test_metrics(records[split], s, fine[split], noncoco[split])
        m80, c80 = E26_TRAIN.coco_f1(records[split], E40D_MODEL.coco80_scores(records[split], s))
        m |= {f"coco80_{k}": m80[k] for k in ("precision", "recall", "f1")}
        m["coco_named_per_image"] = float(np.mean([((x >= 0) & np.asarray(r["coco_name"], bool)).sum() for r, x in zip(records[split], s)]))
        save_json({"name": name, "split": split, **res, **m}, os.path.join(d, f"metrics_{split}.json"))
        res[split] = m
        if split == "test":
            res["counts"] = counts | {"coco80": c80}
    return res


def significance(results):
    """
    直す前と直した後の差の検定（test，画像単位の対応のあるブートストラップ）．

    Args:
        results (dict[str, dict]): 方法 → evaluate の戻り値．

    Returns:
        pd.DataFrame: 組ごとの COCO の F値，COCO F80，open F，hF の差と p 値．
    """
    rows = []
    for a, b in PAIRS:
        ca, cb = results[a]["counts"], results[b]["counts"]
        row = {"before": a, "after": b}
        row |= {f"coco_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco").items()}
        row |= {f"coco80_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco").items()}
        row |= {f"open_f1_{k}": v for k, v in E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open").items()}
        row |= {f"sub_hF_{k}": v for k, v in E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"]).items()}
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(df, changes, filename="fig_summary.png"):
    """
    （a）直した語の規則ごとの数，（b）直す前と後の test の指標．

    Args:
        df (pd.DataFrame): 方法・分割ごとの指標．
        changes (pd.DataFrame): 直した語の一覧．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 3]})
    c = changes.rule.value_counts()
    axes[0].bar(c.index, c.values, color="gray")
    axes[0].set_title(f"(a) fixed senses ({len(changes)} words)")
    t = df[df.split == "test"].set_index("name")
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F"), ("sub_hF", "hF"),
            ("noncoco_recall", "non-COCO covered"), ("noncoco_name_acc", "non-COCO name"))
    order = ["old_alpha", "fixed_alpha", "old_adopted", "fixed_adopted"]
    w = 0.2
    for j, n in enumerate(order):
        axes[1].bar(np.arange(len(cols)) + (j - 1.5) * w, [t.loc[n, k] for k, _ in cols], w, label=n)
    axes[1].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[1].set_title("(b) before / after sense fix (test)")
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    語義を直した木で今の提案を作り直し，直す前と比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tree, changes = build_fixed_tree()
    changes.to_csv(os.path.join(OUTPUT_DIR, "sense_changes.csv"), index=False)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    results = {}
    for name, method in OLD.items():
        recs = {s: old_records(method, s) for s in SPLITS}
        results[name] = evaluate(name, recs, fine, noncoco, os.path.join(E40A_DATA.OUTPUT_DIR, method, "theta_search_dev.csv"))
    ctx = Context(coco, splits, tree)
    for name, lam in NEW.items():
        recs = {s: build_records(ctx, name, lam, s) for s in SPLITS}
        os.makedirs(os.path.join(OUTPUT_DIR, name), exist_ok=True)
        results[name] = evaluate(name, recs, fine, noncoco, os.path.join(OUTPUT_DIR, name, "theta_search_dev.csv"))
        save_json({"name": name, "lambda": lam, "n_theta": N_THETA, "n_words": len(ctx.namer.word_nodes), "n_changes": len(changes)},
                  os.path.join(OUTPUT_DIR, name, "config.json"))
    df = pd.DataFrame([{"name": n, "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
                       for n, r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    sig = significance(results)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    cols = ["name", "split", "kept_per_image", "coco_named_per_image", "f1", "coco80_precision", "coco80_recall", "coco80_f1", "open_f1",
            "sub_hF", "sub_naming_acc", "noncoco_recall", "noncoco_name_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["before", "after", "coco_f1_diff", "coco_f1_p_value", "coco80_f1_diff", "coco80_f1_p_value", "open_f1_diff",
               "open_f1_p_value", "sub_hF_diff", "sub_hF_p_value"]].round(3).to_string(), flush=True)
    plot_summary(df, changes)


if __name__ == "__main__":
    train()
