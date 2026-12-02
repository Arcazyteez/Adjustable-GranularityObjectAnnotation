"""
ex045：80種類の名前と細かい名前の整合を取る（order_087）．学習は行わない．

1. ex044a の rules のキャッシュ（語の文の特徴，VG の共起の表）を本実験にコピーし，ex043 の Context を rules 語彙で作る．
2. ex043 が読み込んだ ex040a の image_quantities が使う ex030 の quantities_split を with_alternatives で包み，箱ごとに
   選び直した場合の名前（"alt_needed"，"alt_out_sub"，"alt_fine_mass"，"alt_coco_name"）も記録した今の提案の箱ごとの量を作る．
   今の名前（out_sub など）は変えないので，共起の補正をかける箱の判定は今のまま．
3. κ ごとに model の apply_consistency で名前を替え，θ を dev の open F で選んで評価する（ex043 の evaluate）．
   κ は dev の open F で選び，整合なし（ex044a の rules）との差を test で画像単位の対応のあるブートストラップで検定する．

実験条件の履歴：
- order_087：KAPPAS = 0.2，0.3，0.5，0.7，0.9，rules 語彙，τ = 0.05，λ = 0.25，N_THETA = 15．
"""
import collections
import json
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import DATASET_DIR, OUTPUT_DIR, load_module
from model import KAPPAS, apply_consistency, branch_positions, in_branch, restricted_choice

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E29_MODEL = load_module("ex029")[1]
E40_DATA, E40_TRAIN = load_module("ex040")[0], load_module("ex040")[2]
E43_TRAIN = load_module("ex043")[2]
E44A_DATA = load_module("ex044a")[0]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
LAMBDA = 0.25
RULES_DIR = os.path.join(E44A_DATA.DATASET_DIR, "rules")
CACHE_FILES = ["text_single.pt", "text_templates.pt", "text_templates_synonyms.pt", "vg_cooc.npz"]
EXPONENTS, DEDUP, MODE = E40_TRAIN.JUDGE[0], E40_TRAIN.JUDGE[1], E40_TRAIN.JUDGE[2]


def with_alternatives(e30):
    """
    ex030 の quantities_split を包み，選び直した場合の名前も返すようにする．

    Args:
        e30 (module): ex043 が読み込んだ ex040a の ex030 の model モジュール．

    Returns:
        callable: 包んだ quantities_split．
    """
    original = e30.quantities_split
    coco = frozenset(e30.E20_DATA.class_synsets().values())
    cache = {}

    def wrapped(namer, p_coarse, p_fine, tau, rule):
        """今の quantities_split の結果に "alt_*" を加える．"""
        q = original(namer, p_coarse, p_fine, tau, rule)
        k = len(q["label"])
        if k == 0:
            return q | {"alt_needed": np.zeros(0, bool), "alt_out_sub": [], "alt_fine_mass": np.zeros(0, np.float32),
                        "alt_coco_name": np.zeros(0, bool)}
        if id(namer) not in cache:
            pos = {n: j for j, n in enumerate(namer.nodes)}
            node_of = {namer.tree["words"][s]: s for s in coco}
            cache[id(namer)] = (pos, node_of, {s: branch_positions(namer.children, pos, s) for s in coco})
        pos, node_of, branches = cache[id(namer)]
        mass = e30.quantities(namer, p_fine, tau, rule)["mass"]
        needed, outs, fm, cn = np.zeros(k, bool), [], np.zeros(k, np.float32), np.zeros(k, bool)
        for b in range(k):
            c = node_of[q["label"][b]]
            needed[b] = not in_branch(namer.tree["parent"], q["out_sub"][b][0], c)
            j = restricted_choice(mass[b], branches[c], namer.depth, tau, pos[c])
            out = e30.E20_TRAIN.node_outputs(namer, [namer.nodes[j]])[0]
            outs.append(out)
            fm[b], cn[b] = mass[b, j], e30.E26_MODEL.is_coco_name(out[0], coco)
        return q | {"alt_needed": needed, "alt_out_sub": outs, "alt_fine_mass": fm, "alt_coco_name": cn}
    return wrapped


def records_with_alternatives(coco, splits, tree):
    """
    選び直した場合の名前を記録した今の提案の箱ごとの量（DATASET_DIR にキャッシュする）．

    Args:
        coco (dict): load_coco の戻り値．
        splits (dict): 分割．
        tree (dict): rules 語彙の木．

    Returns:
        dict[str, list[dict]]: 分割 → 箱の量．
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    for f in CACHE_FILES:
        if not os.path.exists(os.path.join(DATASET_DIR, f)):
            shutil.copy(os.path.join(RULES_DIR, f), DATASET_DIR)
    paths = {s: os.path.join(DATASET_DIR, f"records_alt_{s}.pt") for s in SPLITS}
    if all(os.path.exists(p) for p in paths.values()):
        return {s: torch.load(p, weights_only=False) for s, p in paths.items()}
    E43_TRAIN.DATASET_DIR = DATASET_DIR
    e30 = E43_TRAIN.E40A_TRAIN.E30_MODEL
    e30.quantities_split = with_alternatives(e30)
    ctx = E43_TRAIN.Context(coco, splits, tree)
    out = {s: E43_TRAIN.build_records(ctx, "alt", LAMBDA, s) for s in SPLITS}
    assert all("alt_needed" in r for s in SPLITS for r in out[s])     # 包んだ関数が使われたことを確かめる
    del ctx
    torch.cuda.empty_cache()
    return out


def banana_names(records, theta):
    """
    θ の後に残した箱のうち，バナナに関する名前の数．

    Args:
        records (list[dict]): 箱の量．
        theta (dict): "theta_coco"，"theta_non"．

    Returns:
        dict[str, int]: Synset 名 → 数．
    """
    c = collections.Counter()
    for r in records:
        s = E26_MODEL.effective_scores(r, E29_MODEL.judge_scores(r, EXPONENTS, DEDUP), theta["theta_coco"], theta["theta_non"], MODE)
        c.update(r["out_sub"][k][0] for k in np.where(s >= 0)[0] if r["out_sub"][k][0] and "banana" in r["out_sub"][k][0])
    return dict(c)


def plot_summary(df, chosen, filename="fig_summary.png"):
    """
    κ ごとの dev の open F と hF（左），整合なしと選んだ κ の test の指標（右）．

    Args:
        df (pd.DataFrame): 条件・分割ごとの指標．
        chosen (str): 選んだ条件．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.2, 3]})
    dev = df[(df.split == "dev") & df.name.str.startswith("kappa")]
    k = [float(n.split("_")[1]) for n in dev.name]
    ref = df[(df.split == "dev") & (df.name == "none")].iloc[0]
    axes[0].plot(k, dev.open_f1, "o-", label="open F")
    axes[0].plot(k, dev.sub_hF, "s-", label="hF")
    axes[0].axhline(ref.open_f1, color="C0", ls=":", lw=1)
    axes[0].axhline(ref.sub_hF, color="C1", ls=":", lw=1)
    axes[0].set_xlabel("κ (dotted: no consistency)")
    axes[0].set_title("(a) dev")
    axes[0].legend(fontsize=8)
    t = df[df.split == "test"].set_index("name")
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F"), ("sub_hF", "hF"),
            ("noncoco_recall", "non-COCO covered"), ("noncoco_name_acc", "non-COCO name"))
    for j, n in enumerate(["none", chosen]):
        axes[1].bar(np.arange(len(cols)) + (j - 0.5) * 0.38, [t.loc[n, c] for c, _ in cols], 0.38, label=n)
    axes[1].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[1].set_title("(b) test")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    κ ごとに整合を取った名前で評価し，整合なしと比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tree = json.load(open(os.path.join(RULES_DIR, "vg_tree.json")))
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    base = records_with_alternatives(coco, splits, tree)
    E43_TRAIN.OUTPUT_DIR = OUTPUT_DIR
    conds = {"none": np.inf, **{f"kappa_{k:g}": k for k in KAPPAS}}
    results, switched, recs_by = {}, {}, {}
    for name, kappa in conds.items():
        recs = {s: apply_consistency(base[s], kappa) for s in SPLITS}
        switched[name] = {s: n for s, (_, n) in recs.items()}
        recs_by[name] = {s: r for s, (r, _) in recs.items()}
        os.makedirs(os.path.join(OUTPUT_DIR, name), exist_ok=True)
        curve = (os.path.join(E44A_DATA.OUTPUT_DIR, "rules", "theta_search_dev.csv") if name == "none"
                 else os.path.join(OUTPUT_DIR, name, "theta_search_dev.csv"))
        results[name] = E43_TRAIN.evaluate(name, recs_by[name], fine, noncoco, curve)
    df = pd.DataFrame([{"name": n, "split": s, "kappa": conds[n], "switched": switched[n][s], "theta_coco": r["theta_coco"],
                        "theta_non": r["theta_non"], **r[s]} for n, r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    dev = df[(df.split == "dev") & df.name.str.startswith("kappa")]
    chosen = dev.loc[dev.open_f1.idxmax(), "name"]
    ca, cb = results["none"]["counts"], results[chosen]["counts"]
    sig = pd.DataFrame([{"metric": "coco_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco")},
                        {"metric": "coco80_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco")},
                        {"metric": "open_f1", **E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open")},
                        {"metric": "sub_hF", **E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"])}])
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    bananas = {n: banana_names(recs_by[n]["test"], results[n]) for n in ("none", chosen)}
    save_json({"chosen_by_dev_open_f1": chosen, "banana_test": bananas,
               "alt_needed_ratio": {s: float(np.mean(np.concatenate([r["alt_needed"] for r in base[s]]))) for s in SPLITS}},
              os.path.join(OUTPUT_DIR, "chosen.json"))
    cols = ["name", "split", "switched", "kept_per_image", "coco_named_per_image", "f1", "coco80_precision", "coco80_f1", "open_f1",
            "sub_hF", "sub_naming_acc", "noncoco_recall", "noncoco_name_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print("dev の open F で選んだ κ:", chosen, flush=True)
    print(sig.round(3).to_string(), flush=True)
    print("バナナ（test）:", bananas, flush=True)
    plot_summary(df, chosen)


def low_kappa_analysis(kappas=(0.2, 0.3)):
    """
    事前の基準（dev の open F）で選ばれなかった小さい κ について，整合なしとの差の検定とバナナの名前を求める
    （python train.py low_kappa．θ の探索結果は train で作ったものを使う）．

    Args:
        kappas (tuple[float]): 調べる κ．
    """
    base = {s: torch.load(os.path.join(DATASET_DIR, f"records_alt_{s}.pt"), weights_only=False) for s in SPLITS}
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    E43_TRAIN.OUTPUT_DIR = OUTPUT_DIR
    conds = [("none", np.inf, os.path.join(E44A_DATA.OUTPUT_DIR, "rules", "theta_search_dev.csv"))]
    conds += [(f"kappa_{k:g}", k, os.path.join(OUTPUT_DIR, f"kappa_{k:g}", "theta_search_dev.csv")) for k in kappas]
    res, recs = {}, {}
    for name, k, curve in conds:
        recs[name] = {s: apply_consistency(base[s], k)[0] for s in SPLITS}
        res[name] = E43_TRAIN.evaluate(name, recs[name], fine, noncoco, curve)
    rows = []
    for name, _, _ in conds[1:]:
        ca, cb = res["none"]["counts"], res[name]["counts"]
        rows += [{"name": name, "metric": "coco_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco")},
                 {"name": name, "metric": "coco80_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco")},
                 {"name": name, "metric": "open_f1", **E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open")},
                 {"name": name, "metric": "sub_hF", **E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"])}]
    sig = pd.DataFrame(rows)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test_low_kappa.csv"), index=False)
    bananas = {name: banana_names(recs[name]["test"], res[name]) for name, _, _ in conds}
    m = np.concatenate([r["coco_mass"][r["alt_needed"]] for r in base["test"]])
    save_json({"banana_test": bananas, "coco_mass_percentiles_needed": dict(zip(["p10", "p50", "p90", "p99"], np.percentile(m, [10, 50, 90, 99]).tolist()))},
              os.path.join(OUTPUT_DIR, "low_kappa.json"))
    print(sig[["name", "metric", "diff", "p_value"]].round(3).to_string(), flush=True)
    print("バナナ（test）:", bananas, flush=True)
    print("整合しない箱の m_coco の分位点:", np.percentile(m, [10, 50, 90, 99]).round(3), flush=True)


if __name__ == "__main__":
    import sys
    low_kappa_analysis() if sys.argv[1:] == ["low_kappa"] else train()
