"""
ex039：Alpha-CLIP の名前付けの精度が上がらない原因の分析（order_075）．学習は行わない．

80種類以外の物体の正解の箱（dev 2,914個，test 2,687個）で，名前付けだけを評価する（検出と箱の選別の影響を除く）．
指標は，正解の語の順位（Top-1，Top-5，Top-20，中央値．正解の語が木にある物体のみ）と，今の名前の付け方（式3，式4，τ = 0.05）で
出した名前の正解率（ex023 の instance_score が exact，finer，coarse_correct）である．温度 T などは dev の正解率で選び，test で評価する．

- E1_models（画像の側）：画像のモデル（MODELS）を変える．大きさ（COCO の基準）ごとにも求める．
- E2_prompts（語の側）：Alpha-CLIP ViT-B/16 の語の文を変える（single，templates_synonyms（ex030），hypernym，gloss）．
- E3_vocab（語彙の競合）：(a) 正解の語の枠の中だけでの順位（枠が分かっている場合の上限），(b) 画像の COCO の物体と VG で一緒に写る
  語の上位 K 個に絞ったときの，正解の語が残る割合とその中での順位，(c) 共起による確率の補正（λ）．画像の COCO の物体には正解の注釈を
  使うため，(b)(c) は診断（上限）である．
- E4_combo：Alpha-CLIP と E1 で最良の他のモデルの確率の幾何平均（重み w）と，共起の補正の組み合わせ．
- 有意差：test で，基準（Alpha-CLIP ViT-B/16，single）との名前の正解率の差を，物体単位の対応のあるブートストラップ（1000回）で検定する．
"""
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, cached_noncoco_features, load_module, load_sets, vg_cooccurrence
from model import (MODELS, cooc_prior, encode_texts, ensemble, load_embedder, model_scale, namer_with, names, prompt_text, ranks,
                   reweight, word_probs)

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA, E19_TRAIN = load_module("ex019")[0], load_module("ex019")[2]
E23_TRAIN = load_module("ex023")[2]
E30_DATA, E30_TRAIN = load_module("ex030")[0], load_module("ex030")[2]
E31_DATA = load_module("ex031")[0]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
BASE_MODEL = "AlphaCLIP-ViT-B16_crop"
TEMPS = [0.5, 1.0, 2.0]
PROMPT_KINDS = ["single", "templates_synonyms", "hypernym", "gloss"]
K_LIST = [20, 50, 100, 200, 500]
LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
SIZE_BINS = [0, 32 ** 2, 96 ** 2, np.inf]
SIZE_NAMES = ["small", "medium", "large"]
CORRECT = {"exact", "finer", "coarse_correct"}
N_BOOTSTRAP = 1000


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------
def instance_table(data, namer):
    """
    80種類以外の物体の正解の表（特徴の順と同じ：画像の順，その中の正解の順）．

    Args:
        data (dict): load_sets の戻り値．
        namer (TreeNamer): 命名器．

    Returns:
        pd.DataFrame: "image_id"，"gt_synset"（Synset．"gt" は pandas の比較のメソッドと名前が重なるため使わない），"gt_index"（木の語の位置，無ければ None），"frame"，"area"，"size"，"classes"（COCO の番号）．
    """
    coco_names = [n for n, _ in E19_DATA.coco80_vocab()]
    rows = []
    for i, items in data["noncoco"]["instances"].items():
        classes = [coco_names.index(c) for c in data["coco"]["classes"].get(i, []) if c in coco_names]
        for item in items:
            x0, y0, x1, y1 = item["box"]
            k = namer.index.get(item["synset"])
            area = (x1 - x0) * (y1 - y0)
            rows.append({"image_id": i, "gt_synset": item["synset"], "gt_index": k,
                         "frame": namer.tree["frame"].get(item["synset"]) if k is not None else None, "area": area,
                         "size": SIZE_NAMES[int(np.digitize(area, SIZE_BINS[1:-1]))], "classes": classes})
    df = pd.DataFrame(rows)
    # None が混ざると pandas が小数（NaN）の列にするため，整数か None の object の列に戻す
    df["gt_index"] = pd.Series([int(k) if k is not None else None for k in (r["gt_index"] for r in rows)], dtype=object)
    return df


def features(name, split, data, coco):
    """
    80種類以外の物体の正解の箱の特徴（Alpha-CLIP はキャッシュ，CLIP と SigLIP は切り抜き画像から求めて DATASET_DIR にキャッシュ）．

    Args:
        name (str): MODELS のキー．
        split (str): 分割．
        data (dict): load_sets の戻り値．
        coco (dict): load_coco の戻り値．

    Returns:
        torch.Tensor: 特徴（全ての正解の数×D，instance_table の順）．
    """
    boxes = data["noncoco"]["boxes"]
    if MODELS[name] is None:
        f = cached_noncoco_features(name, split)
    else:
        path = os.path.join(DATASET_DIR, f"feat_noncoco_{split}_{name}.pt")
        if os.path.exists(path):
            f = torch.load(path, weights_only=False)
        else:
            emb, f = load_embedder(name), {}
            for i, b in tqdm(boxes.items(), desc=f"特徴 {name} {split}", leave=False):
                f[i] = (emb.image_features([E19_DATA.make_crop(E19_DATA.load_image(coco, i), x) for x in b]).cpu()
                        if len(b) else torch.zeros(0, 1))
            os.makedirs(DATASET_DIR, exist_ok=True)
            torch.save(f, path)
            del emb
            torch.cuda.empty_cache()
    return torch.cat([f[i].float() for i in data["noncoco"]["instances"] if len(boxes[i])])


def model_namer(name, base, alpha_base):
    """
    モデルの命名器（語の文は single）．

    Args:
        name (str): MODELS のキー．
        base (TreeNamer): ex030 の Alpha-CLIP ViT-B/16 の命名器（single）．
        alpha_base: Alpha-CLIP ViT-B/16 の文のモデル（OpenCLIPEmbedder）．

    Returns:
        TreeNamer: 命名器．
    """
    if name == BASE_MODEL:
        return base
    if name == "AlphaCLIP-ViT-L14_crop":
        text = torch.load(os.path.join(E31_DATA.DATASET_DIR, "text_single_AlphaCLIP-ViT-L14_crop.pt"), weights_only=False)
        return namer_with(base, text.float().cpu(), model_scale(alpha_base))
    path = os.path.join(DATASET_DIR, f"text_single_{name}.pt")
    emb = None
    if not os.path.exists(path):
        emb = load_embedder(name)
        torch.save(encode_texts(emb, [prompt_text(base.tree["words"][n], base.tree["synset"][n], "single") for n in base.word_nodes]), path)
    scale_path = os.path.join(DATASET_DIR, f"scale_{name}.npy")
    if not os.path.exists(scale_path):
        emb = emb or load_embedder(name)
        np.save(scale_path, model_scale(emb))
    del emb
    torch.cuda.empty_cache()
    return namer_with(base, torch.load(path, weights_only=False), float(np.load(scale_path)))


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------
def correct_of(namer, p, inst):
    """
    名前が正しいか．

    Args:
        namer (TreeNamer): 命名器．
        p (np.ndarray): 確率（G×W）．
        inst (pd.DataFrame): instance_table の戻り値．

    Returns:
        np.ndarray: 正しいか（G，bool）．
    """
    out = names(namer, p)
    return np.array([pred is not None and E23_TRAIN.instance_score(pred, gt)["status"] in CORRECT for pred, gt in zip(out, inst["gt_synset"])])


def metrics(namer, p, inst):
    """
    正解の語の順位の指標と名前の正解率．

    Args:
        namer (TreeNamer): 命名器．
        p (np.ndarray): 確率（G×W）．
        inst (pd.DataFrame): instance_table の戻り値．

    Returns:
        tuple[dict, np.ndarray]: 指標，物体ごとの正しさ（G）．
    """
    r = ranks(p, list(inst.gt_index))
    r = r[~np.isnan(r)]
    ok = correct_of(namer, p, inst)
    return {"top1": float((r <= 1).mean()), "top5": float((r <= 5).mean()), "top20": float((r <= 20).mean()),
            "median_rank": float(np.median(r)), "name_acc": float(ok.mean())}, ok


def choose(dev_scores, grid):
    """
    dev の名前の正解率が最大の値．

    Args:
        dev_scores (list[float]): grid の各値の dev の正解率．
        grid (list): 値．

    Returns:
        object: 選んだ値．
    """
    return grid[int(np.argmax(dev_scores))]


def bootstrap(ok_a, ok_b, n=N_BOOTSTRAP, seed=SEED):
    """
    名前の正解率の差（b − a）の物体単位の対応のあるブートストラップ．

    Args:
        ok_a (np.ndarray): 基準の正しさ（G，bool）．
        ok_b (np.ndarray): 比べる方法の正しさ（G，bool）．
        n (int): 回数．
        seed (int): seed．

    Returns:
        dict: "diff"，"ci_low"，"ci_high"，"p_value"（両側）．
    """
    rng = np.random.default_rng(seed)
    d = ok_b.astype(float) - ok_a.astype(float)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "ci_low": float(np.quantile(boots, 0.025)), "ci_high": float(np.quantile(boots, 0.975)),
            "p_value": float(min(p, 1.0))}


class Runner:
    """分割ごとの正解の表と特徴を持ち，条件を dev で選んで test で評価する．"""

    def __init__(self, inst, feats):
        """
        Args:
            inst (dict[str, pd.DataFrame]): 分割 → instance_table．
            feats (dict[tuple[str, str], torch.Tensor]): (モデル, 分割) → 特徴．
        """
        self.inst, self.feats, self.ok, self.rows = inst, feats, {}, []

    def probs(self, namer, model, split, temperature):
        """
        語の確率．

        Args:
            namer (TreeNamer): 命名器．
            model (str): モデル名．
            split (str): 分割．
            temperature (float): T．

        Returns:
            np.ndarray: 確率（G×W）．
        """
        return word_probs(namer, self.feats[(model, split)], temperature)

    def record(self, experiment, method, namer, p_by_split, **cond):
        """
        dev と test の指標を記録する（test の物体ごとの正しさも保存する）．

        Args:
            experiment (str): 実験名．
            method (str): 手法名．
            namer (TreeNamer): 命名器．
            p_by_split (dict[str, np.ndarray]): 分割 → 確率．
            **cond: 条件．

        Returns:
            dict[str, dict]: 分割 → 指標．
        """
        out = {}
        for split, p in p_by_split.items():
            m, ok = metrics(namer, p, self.inst[split])
            out[split] = m
            self.rows.append({"experiment": experiment, "method": method, "split": split, **cond, **m})
            if split == "test":
                self.ok[method] = ok
        return out


def tune_temperature(runner, namer, model):
    """
    T を dev の正解率で選ぶ．

    Args:
        runner (Runner): 評価器．
        namer (TreeNamer): 命名器．
        model (str): 特徴のモデル名．

    Returns:
        float: T．
    """
    return choose([correct_of(namer, runner.probs(namer, model, "dev", t), runner.inst["dev"]).mean() for t in TEMPS], TEMPS)


# ---------------------------------------------------------------------------
# 実験
# ---------------------------------------------------------------------------
def run_models(runner, base, alpha_base):
    """
    E1_models：画像のモデルを変える．

    Args:
        runner (Runner): 評価器．
        base (TreeNamer): Alpha-CLIP ViT-B/16 の命名器．
        alpha_base: Alpha-CLIP ViT-B/16 の文のモデル．

    Returns:
        dict[str, tuple[TreeNamer, float]]: モデル → (命名器，選んだ T)．
    """
    out, size_rows = {}, []
    for name in tqdm(MODELS, desc="E1 モデル", leave=False):
        namer = model_namer(name, base, alpha_base)
        t = tune_temperature(runner, namer, name)
        p = {sp: runner.probs(namer, name, sp, t) for sp in SPLITS}
        runner.record("E1_models", name, namer, p, temperature=t)
        inst = runner.inst["test"]
        for size in SIZE_NAMES:
            mask = (inst["size"] == size).values
            m, _ = metrics(namer, p["test"][mask], inst[mask].reset_index(drop=True))
            size_rows.append({"model": name, "size": size, "n": int(mask.sum()), **m})
        out[name] = (namer, t)
    pd.DataFrame(size_rows).to_csv(os.path.join(OUTPUT_DIR, "E1_models_by_size_test.csv"), index=False)
    return out


def run_prompts(runner, base, alpha_base):
    """
    E2_prompts：Alpha-CLIP ViT-B/16 の語の文を変える．

    Args:
        runner (Runner): 評価器．
        base (TreeNamer): 命名器（single）．
        alpha_base: Alpha-CLIP ViT-B/16 の文のモデル．
    """
    for kind in tqdm(PROMPT_KINDS, desc="E2 文", leave=False):
        if kind == "single":
            namer = base
        elif kind == "templates_synonyms":
            namer = namer_with(base, torch.load(os.path.join(E30_DATA.DATASET_DIR, "text_templates_synonyms.pt"), weights_only=False),
                               base.scale)
        else:
            path = os.path.join(DATASET_DIR, f"text_{kind}_{BASE_MODEL}.pt")
            if not os.path.exists(path):
                os.makedirs(DATASET_DIR, exist_ok=True)
                texts = [prompt_text(base.tree["words"][n], base.tree["synset"][n], kind) for n in base.word_nodes]
                torch.save(encode_texts(alpha_base, texts), path)
            namer = namer_with(base, torch.load(path, weights_only=False), base.scale)
        t = tune_temperature(runner, namer, BASE_MODEL)
        runner.record("E2_prompts", f"prompt_{kind}", namer, {sp: runner.probs(namer, BASE_MODEL, sp, t) for sp in SPLITS},
                      temperature=t)


def frame_top1(p, inst, namer):
    """
    正解の語の枠の中だけで比べたときの Top-1 の割合（正解の語が木にある物体のみ）．

    Args:
        p (np.ndarray): 確率（G×W）．
        inst (pd.DataFrame): instance_table の戻り値．
        namer (TreeNamer): 命名器．

    Returns:
        float: 割合．
    """
    frames = np.array([namer.tree["frame"].get(n) for n in namer.word_nodes], dtype=object)
    hits = [p[k, frames == f].max() <= p[k, g] for k, (g, f) in enumerate(zip(inst.gt_index, inst.frame)) if g is not None]
    return float(np.mean(hits))


def restricted(p, inst, C, N, k):
    """
    共起の上位 K 語に絞ったときの，正解の語が残る割合と，その中での Top-1・Top-5 の割合（正解の語が木にある物体のみ）．

    Args:
        p (np.ndarray): 確率（G×W）．
        inst (pd.DataFrame): instance_table の戻り値．
        C (np.ndarray): 共起の回数．
        N (np.ndarray): クラスの画像の数．
        k (int): K．

    Returns:
        dict: "coverage"，"top1_within"，"top5_within"．
    """
    cov, t1, t5 = [], [], []
    for row, g, cl in zip(p, inst.gt_index, inst.classes):
        if g is None:
            continue
        q = cooc_prior(C, N, cl)
        keep = np.ones(len(row), bool) if q is None else np.isin(np.arange(len(row)), np.argsort(-q)[:k])
        cov.append(bool(keep[g]))
        r = int((row[keep] > row[g]).sum() + 1) if keep[g] else 10 ** 6
        t1.append(r <= 1)
        t5.append(r <= 5)
    return {"coverage": float(np.mean(cov)), "top1_within": float(np.mean(t1)), "top5_within": float(np.mean(t5))}


def reweighted(p, inst, C, N, lam):
    """
    共起で補正した確率（画像の COCO の物体ごと）．

    Args:
        p (np.ndarray): 確率（G×W）．
        inst (pd.DataFrame): instance_table の戻り値．
        C (np.ndarray): 共起の回数．
        N (np.ndarray): クラスの画像の数．
        lam (float): λ．

    Returns:
        np.ndarray: 確率（G×W）．
    """
    return np.concatenate([reweight(row[None], cooc_prior(C, N, cl), lam) for row, cl in zip(p, inst.classes)]) if len(p) else p


def run_vocab(runner, namers, C, N, models):
    """
    E3_vocab：枠の中の順位，共起の上位 K 語への絞り込み，共起による補正．

    Args:
        runner (Runner): 評価器．
        namers (dict): run_models の戻り値．
        C (np.ndarray): 共起の回数．
        N (np.ndarray): クラスの画像の数．
        models (list[str]): 調べるモデル．

    Returns:
        dict[str, float]: モデル → dev で選んだ λ．
    """
    rows, lams = [], {}
    for name in models:
        namer, t = namers[name]
        p = {sp: runner.probs(namer, name, sp, t) for sp in SPLITS}
        for sp in SPLITS:
            rows.append({"model": name, "split": sp, "kind": "frame_oracle", "k": None, "top1_within": frame_top1(p[sp], runner.inst[sp], namer)})
            for k in K_LIST:
                rows.append({"model": name, "split": sp, "kind": "cooc_topk", "k": k, **restricted(p[sp], runner.inst[sp], C, N, k)})
        dev = [correct_of(namer, reweighted(p["dev"], runner.inst["dev"], C, N, lam), runner.inst["dev"]).mean() for lam in LAMBDAS]
        lams[name] = choose(dev, LAMBDAS)
        for lam, acc in zip(LAMBDAS, dev):
            rows.append({"model": name, "split": "dev", "kind": "reweight_grid", "k": None, "lambda": lam, "name_acc": float(acc)})
        runner.record("E3_vocab", f"{name}+cooc", namer, {sp: reweighted(p[sp], runner.inst[sp], C, N, lams[name]) for sp in SPLITS},
                      temperature=t, lam=lams[name])
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "E3_vocab.csv"), index=False)
    return lams


def run_combo(runner, namers, C, N, other, lam):
    """
    E4_combo：Alpha-CLIP と他のモデルの幾何平均（w は dev で選ぶ）と，共起の補正の組み合わせ．

    Args:
        runner (Runner): 評価器．
        namers (dict): run_models の戻り値．
        C (np.ndarray): 共起の回数．
        N (np.ndarray): クラスの画像の数．
        other (str): 組み合わせるモデル．
        lam (float): 共起の補正の λ．
    """
    (na, ta), (nb, tb) = namers[BASE_MODEL], namers[other]
    pa = {sp: runner.probs(na, BASE_MODEL, sp, ta) for sp in SPLITS}
    pb = {sp: runner.probs(nb, other, sp, tb) for sp in SPLITS}
    w = choose([correct_of(na, ensemble(pa["dev"], pb["dev"], w), runner.inst["dev"]).mean() for w in WEIGHTS], WEIGHTS)
    pe = {sp: ensemble(pa[sp], pb[sp], w) for sp in SPLITS}
    runner.record("E4_combo", f"Alpha+{other}", na, pe, weight=w)
    lam2 = choose([correct_of(na, reweighted(pe["dev"], runner.inst["dev"], C, N, l), runner.inst["dev"]).mean() for l in LAMBDAS], LAMBDAS)
    runner.record("E4_combo", f"Alpha+{other}+cooc", na, {sp: reweighted(pe[sp], runner.inst[sp], C, N, lam2) for sp in SPLITS},
                  weight=w, lam=lam2)


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def plot_summary(summary, by_size, vocab, filename="fig_summary.png"):
    """
    (a) モデルごとの Top-5 と名前の正解率，(b) 大きさごとの名前の正解率，(c) 共起の上位 K 語への絞り込み（test）．

    Args:
        summary (pd.DataFrame): 全ての手法の表．
        by_size (pd.DataFrame): E1 の大きさごとの表．
        vocab (pd.DataFrame): E3 の表．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    t = summary[(summary.split == "test")].reset_index(drop=True)
    x = np.arange(len(t))
    axes[0].bar(x - 0.2, t.top5, 0.4, label="GT word in top-5")
    axes[0].bar(x + 0.2, t.name_acc, 0.4, label="name accuracy")
    axes[0].set_xticks(x, t.method, rotation=60, ha="right", fontsize=7)
    axes[0].set_title("(a) all methods (test)")
    axes[0].legend(fontsize=8)
    for m, g in by_size.groupby("model", sort=False):
        axes[1].plot(SIZE_NAMES, g.set_index("size").loc[SIZE_NAMES, "name_acc"], marker="o", label=m)
    axes[1].set_ylabel("name accuracy (test)")
    axes[1].set_title("(b) by object size")
    axes[1].legend(fontsize=7)
    v = vocab[(vocab.kind == "cooc_topk") & (vocab.split == "test")]
    for m, g in v.groupby("model", sort=False):
        axes[2].plot(g.k, g.coverage, marker="o", label=f"{m}: GT kept")
        axes[2].plot(g.k, g.top1_within, marker="s", ls="--", label=f"{m}: top-1 within")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("K (top co-occurring words kept)")
    axes[2].set_title("(c) narrowing by VG co-occurrence (oracle COCO labels)")
    axes[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    E1〜E4 を実行する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {sp: load_sets(coco, splits, sp) for sp in SPLITS}
    pool = E19_TRAIN.EmbedderPool()
    base = E30_TRAIN.load_namers(pool)["single"]
    alpha_base = pool.get(E30_TRAIN.EMB).base
    inst = {sp: instance_table(data[sp], base) for sp in SPLITS}
    feats = {(m, sp): features(m, sp, data[sp], coco) for m, sp in itertools.product(MODELS, SPLITS)}
    for m, sp in feats:
        assert len(feats[(m, sp)]) == len(inst[sp]), (m, sp)
    runner = Runner(inst, feats)
    namers = run_models(runner, base, alpha_base)
    run_prompts(runner, base, alpha_base)
    coco_syn = [s for _, s in E19_DATA.coco80_vocab()]
    C, N = vg_cooccurrence([base.tree["synset"][n] for n in base.word_nodes], coco_syn)
    e1 = pd.DataFrame([r for r in runner.rows if r["experiment"] == "E1_models" and r["split"] == "dev"])
    other = e1[e1.method != BASE_MODEL].sort_values("name_acc").method.iloc[-1]
    lams = run_vocab(runner, namers, C, N, [BASE_MODEL, other])
    run_combo(runner, namers, C, N, other, lams[BASE_MODEL])
    summary = pd.DataFrame(runner.rows)
    summary.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    sig = pd.DataFrame([{"method": m, **bootstrap(runner.ok[BASE_MODEL], ok)} for m, ok in runner.ok.items() if m != BASE_MODEL])
    sig.to_csv(os.path.join(OUTPUT_DIR, "bootstrap_test.csv"), index=False)
    print(summary.round(3).to_string(), flush=True)
    print(pd.read_csv(os.path.join(OUTPUT_DIR, "E1_models_by_size_test.csv")).round(3).to_string(), flush=True)
    vocab = pd.read_csv(os.path.join(OUTPUT_DIR, "E3_vocab.csv"))
    print(vocab.round(3).to_string(), flush=True)
    print(sig.round(3).to_string(), flush=True)
    plot_summary(summary, pd.read_csv(os.path.join(OUTPUT_DIR, "E1_models_by_size_test.csv")), vocab)


if __name__ == "__main__":
    train()
