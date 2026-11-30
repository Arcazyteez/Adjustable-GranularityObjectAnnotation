"""
ex024：Alpha-CLIP の入力の混合（A）と，小さい箱の入力の切り替え（B）の評価（order_058）．

学習は行わず，正解の箱に対する名前の付け方（枝ごとに足す方法，式3〜式5）だけを比べる．
評価は COCO の物体（ex020 の評価．キャプションによる細かい正解）と80種類以外の物体（ex023 の評価．LVIS の Synset）の両方で行う．

条件（CONDITIONS）：
- single：crop（今の提案），context1.5，context2，full（写真全体＋αマスク），CLIP（参考．CLIP-ViT-B/32 の切り抜き）
- switch（B）：面積が 32² 画素未満の箱だけ context1.5，context2，full にし，それ以外は crop
- mix（A）：p = w p_crop + (1 − w) p_other，w ∈ {0.25, 0.5, 0.75}，other ∈ {context1.5，context2，full，CLIP（参考）}
T と τ：COCO の dev で選んだ T = 1，τ = 0.05（fixed）を主とし，ex020 と同じ格子（T 5通り × τ 12通り）から
dev の COCO の hF と80種類以外の物体の hF の平均が最大の条件（dev_avg）も選ぶ．test は選んだ条件で1回だけ測る．

指標：
- COCO の物体（test 912個）：hF，命名の正解率，細かくて正しい割合（ex020 の finer_acc）
- 80種類以外の物体（test 2,687個）：hF，命名の正解率，正解以上に細かい割合（ex023 の fine_acc）
- 80種類の名前の正解率（式5．COCO の test の全ての正解の物体）
差は画像単位の対応のあるブートストラップ（crop との比較）で検定する．
"""
import itertools
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from data import OUTPUT_DIR, SMALL_AREA, box_areas, load_module, load_sets
from model import coarse_class, combine, load_namer, name_from_mass, subtree_masses, word_probs

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
SETS = ["coco", "noncoco"]
INPUTS = {"crop": "AlphaCLIP-ViT-B16_crop", "context1.5": "AlphaCLIP-ViT-B16_context1.5",
          "context2": "AlphaCLIP-ViT-B16_context2", "full": "AlphaCLIP-ViT-B16_full", "CLIP": "CLIP-ViT-B32"}
OTHERS = ["context1.5", "context2", "full"]
WEIGHTS = [0.25, 0.5, 0.75]
CONDITIONS = {
    **{m: {"kind": "single", "a": m} for m in ["crop", *OTHERS, "CLIP"]},
    **{f"switch_{m}": {"kind": "switch", "a": "crop", "b": m} for m in OTHERS},
    **{f"mix_{m}_w{w}": {"kind": "mix", "a": "crop", "b": m, "w": w} for m, w in itertools.product([*OTHERS, "CLIP"], WEIGHTS)},
}
GRID_T, GRID_TAU = E20_TRAIN.GRID_T, E20_TRAIN.GRID_TAU
FIXED = {"T": 1, "tau": 0.05}
KEYS = {"coco": ["hP", "hR", "hF", "naming_acc", "finer_acc", "rate_wrong", "rate_none"],
        "noncoco": ["hP", "hR", "hF", "name_acc", "fine_acc", "rate_wrong", "rate_none"]}


def result_dir(experiment, method, condition, seed=SEED):
    """
    結果の保存先 outputs/ex024_alphaclip_input_mix/{実験}/{手法}/{条件}/{seed}/ を返す（作成する）．

    Args:
        experiment (str): 実験名．
        method (str): 手法名（条件の名前）．
        condition (str): T と τ の選び方（"fixed" または "dev_avg"）．
        seed (int): seed．

    Returns:
        str: ディレクトリのパス．
    """
    d = os.path.join(OUTPUT_DIR, experiment, method, condition, str(seed))
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 特徴と確率
# ---------------------------------------------------------------------------
def load_features(pool, coco, data):
    """
    全ての入力について，COCO の正解の箱と80種類以外の物体の箱の特徴を読み込む（無ければ計算して保存する）．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．

    Returns:
        dict: (分割, 集合, 入力) → 画像ID → 特徴（K×D）．
    """
    feats = {}
    for split, (inp, emb) in itertools.product(SPLITS, INPUTS.items()):
        f = E19_TRAIN.cached_features(pool, coco, emb, data[split]["coco"]["boxes"], f"gt_{split}")
        feats[(split, "coco", inp)] = {i: f[i]["feats"] for i in data[split]["coco"]["boxes"]}
        feats[(split, "noncoco", inp)] = E23_TRAIN.cached_gt_features(pool, coco, emb, data[split]["noncoco"]["boxes"], split)
    return feats


def all_probs(namers, feats, data, temperature):
    """
    1つの温度 T で，全ての (分割, 集合, 入力) の語の確率を求める．

    Args:
        namers (dict[str, TreeNamer]): "alpha" と "clip" の命名器．
        feats (dict): load_features の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        temperature (float): 温度 T．

    Returns:
        dict: (分割, 集合, 入力) → 画像ID → 確率（K×W）．
    """
    out = {}
    for (split, s, inp), f in feats.items():
        namer = namers["clip" if inp == "CLIP" else "alpha"]
        out[(split, s, inp)] = {i: word_probs(namer, f[i], temperature) for i in data[split][s]["boxes"]}
    return out


def condition_masses(namer, probs, data, recipe):
    """
    1つの条件の枝の合計を，全ての (分割, 集合) の画像ごとに求める．

    Args:
        namer (TreeNamer): 木の命名器（Alpha-CLIP と CLIP で木は同じ）．
        probs (dict): all_probs の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        recipe (dict): CONDITIONS の値．

    Returns:
        dict: (分割, 集合) → 画像ID → 枝の合計（K×N）．
    """
    inputs = [recipe["a"]] + ([recipe["b"]] if "b" in recipe else [])
    out = {}
    for split, s in itertools.product(SPLITS, SETS):
        boxes = data[split][s]["boxes"]
        out[(split, s)] = {i: subtree_masses(namer, combine(recipe, {k: probs[(split, s, k)][i] for k in inputs}, box_areas(b)))
                           for i, b in boxes.items()}
    return out


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------
def evaluate_set(namer, masses, data, split, s, tau, keep=False):
    """
    1つの (分割, 集合) を τ で命名して評価する．

    Args:
        namer (TreeNamer): 命名器．
        masses (dict): condition_masses の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        split (str): 分割．
        s (str): "coco" または "noncoco"．
        tau (float): τ．
        keep (bool): 物体ごとの結果と画像ごとの計数を返すかどうか．

    Returns:
        tuple[dict, np.ndarray | None, list[dict] | None]: 指標，画像ごとの計数（N×3），物体ごとの結果．
    """
    outs = {i: name_from_mass(namer, m, tau) if len(m) else [] for i, m in masses[(split, s)].items()}
    d = data[split][s]
    if s == "coco":
        regions = {"assign": {i: {g: g for g in range(len(b))} for i, b in d["boxes"].items()}}
        m, counts, rows = E20_TRAIN.evaluate(d["instances"], regions, outs, keep_rows=keep)
    else:
        m, counts, rows = E23_TRAIN.evaluate(d["instances"], E23_TRAIN.gt_outputs(outs), keep_rows=keep)
    return m, (counts if keep else None), (rows if keep else None)


def class_accuracy(namer, masses, data, split):
    """
    80種類の名前（式5）の正解率（COCO の全ての正解の物体）．

    Args:
        namer (TreeNamer): 命名器．
        masses (dict): condition_masses の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        split (str): 分割．

    Returns:
        float: 正解率．
    """
    synsets = E20_DATA.class_synsets()
    ok = n = 0
    for i, m in masses[(split, "coco")].items():
        pred = coarse_class(namer, m)
        ok += sum(p == synsets[c] for p, c in zip(pred, data[split]["coco"]["classes"][i]))
        n += len(pred)
    return safe_div(ok, n)


def flat_metrics(per_set, class_acc):
    """
    集合ごとの指標を1行の辞書にする．

    Args:
        per_set (dict[str, dict]): 集合 → 指標．
        class_acc (float): 80種類の名前の正解率．

    Returns:
        dict: "coco_hF"，"noncoco_hF"，"avg_hF"，"class_acc" など．
    """
    row = {f"{s}_{k}": per_set[s][k] for s in SETS for k in KEYS[s]}
    return row | {"avg_hF": (per_set["coco"]["hF"] + per_set["noncoco"]["hF"]) / 2, "class_acc": class_acc}


def run_grid(namers, feats, data):
    """
    全ての条件 × T × τ × 分割の指標を求め，条件ごとの格子の表を保存する．

    Args:
        namers (dict[str, TreeNamer]): 命名器．
        feats (dict): load_features の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．

    Returns:
        pd.DataFrame: 全ての行（"condition"，"T"，"tau"，"split" と指標）．
    """
    path = os.path.join(OUTPUT_DIR, "E1_gt", "grid_all.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    rows = []
    namer = namers["alpha"]
    for T in GRID_T:
        probs = all_probs(namers, feats, data, T)
        for name, recipe in tqdm(CONDITIONS.items(), desc=f"T={T}", leave=False):
            masses = condition_masses(namer, probs, data, recipe)
            cacc = {split: class_accuracy(namer, masses, data, split) for split in SPLITS}
            for tau, split in itertools.product(GRID_TAU, SPLITS):
                per_set = {s: evaluate_set(namer, masses, data, split, s, tau)[0] for s in SETS}
                rows.append({"condition": name, "T": T, "tau": tau, "split": split, **flat_metrics(per_set, cacc[split])})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    for name, g in df.groupby("condition"):
        g.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", f"grid_{name}.csv"), index=False)
    return df


def select(df):
    """
    条件ごとに，fixed（T = 1，τ = 0.05）と dev_avg（dev の2つの hF の平均が最大）の T，τ を選ぶ．

    Args:
        df (pd.DataFrame): run_grid の戻り値．

    Returns:
        dict[str, dict[str, dict]]: 条件 → 選び方 → {"T"，"tau"}．
    """
    out = {}
    dev = df[df.split == "dev"]
    for name, g in dev.groupby("condition", sort=False):
        best = g.loc[g.avg_hF.idxmax()]
        out[name] = {"fixed": dict(FIXED), "dev_avg": {"T": float(best["T"]), "tau": float(best["tau"])}}
    return out


def evaluate_selected(namers, feats, data, chosen):
    """
    選んだ T，τ で dev と test を評価し，指標，物体ごとの結果，画像ごとの計数を保存する．

    Args:
        namers (dict[str, TreeNamer]): 命名器．
        feats (dict): load_features の戻り値．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        chosen (dict): select の戻り値．

    Returns:
        tuple[pd.DataFrame, dict]: test の表，(条件, 選び方, 集合) → test の計数（N×3）．
    """
    rows, counts, cache = [], {}, {}
    namer = namers["alpha"]
    for name, sel in itertools.product(CONDITIONS, ("fixed", "dev_avg")):
        T, tau = chosen[name][sel]["T"], chosen[name][sel]["tau"]
        if T not in cache:
            cache = {T: all_probs(namers, feats, data, T)}
        masses = condition_masses(namer, cache[T], data, CONDITIONS[name])
        d = result_dir("E1_gt", name, sel)
        for split in SPLITS:
            per_set = {}
            for s in SETS:
                m, c, r = evaluate_set(namer, masses, data, split, s, tau, keep=True)
                per_set[s] = m | {"hF_ci95": E20_TRAIN.bootstrap_hf(c)}
                np.save(os.path.join(d, f"counts_{s}_{split}.npy"), c)
                pd.DataFrame(r).to_csv(os.path.join(d, f"rows_{s}_{split}.csv"), index=False)
                if split == "test":
                    counts[(name, sel, s)] = c
            cacc = class_accuracy(namer, masses, data, split)
            save_json({"condition": name, "recipe": CONDITIONS[name], "T": T, "tau": tau, "split": split,
                       "class_acc": cacc, **per_set}, os.path.join(d, f"metrics_{split}.json"))
            rows.append({"condition": name, "selection": sel, "T": T, "tau": tau, "split": split,
                         **flat_metrics(per_set, cacc),
                         **{f"{s}_hF_ci95": per_set[s]["hF_ci95"] for s in SETS}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "summary.csv"), index=False)
    return df[df.split == "test"], counts


def significance(counts):
    """
    各条件と crop（fixed）の hF の差を，集合ごとに画像単位の対応のあるブートストラップで検定する．

    Args:
        counts (dict): evaluate_selected の計数．

    Returns:
        pd.DataFrame: 検定の表（b − a，a は crop）．
    """
    rows = []
    for name, sel, s in itertools.product(CONDITIONS, ("fixed", "dev_avg"), SETS):
        if (name, sel) == ("crop", "fixed"):
            continue
        r = E20_TRAIN.paired_bootstrap_hf(counts[("crop", "fixed", s)], counts[(name, sel, s)])
        rows.append({"a": "crop(fixed)", "b": f"{name}({sel})", "set": s, **r})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "paired_bootstrap_test.csv"), index=False)
    return df


def size_table(data, names=("crop", "context1.5", "full", "switch_full", "switch_context1.5", "mix_context1.5_w0.5", "CLIP")):
    """
    80種類以外の物体の test の結果（fixed）を，物体の大きさ（面積 32²，96² 画素）ごとに集計する．

    Args:
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        names (tuple[str]): 集計する条件．

    Returns:
        pd.DataFrame: 条件 × 大きさごとの物体数，命名の正解率，正解以上に細かい割合，person と出力した割合．
    """
    inst = data["test"]["noncoco"]["instances"]
    out = []
    for name in names:
        rows = pd.read_csv(os.path.join(result_dir("E1_gt", name, "fixed"), "rows_noncoco_test.csv"))
        area = [box_areas([inst[i][g]["box"]])[0] for i, g in zip(rows.image_id, rows.gt_index)]
        rows["size"] = pd.cut(area, [0, SMALL_AREA, 96 ** 2, np.inf], labels=["small", "medium", "large"])
        rows["correct"] = rows.status.isin(["exact", "finer", "coarse_correct"])
        rows["fine"] = rows.status.isin(["exact", "finer"])
        t = rows.groupby("size", observed=False).agg(n=("status", "size"), name_acc=("correct", "mean"),
                                                     fine_acc=("fine", "mean"),
                                                     rate_person=("output", lambda x: (x == "person").mean())).reset_index()
        out.append(t.assign(condition=name))
    df = pd.concat(out)
    df.to_csv(os.path.join(OUTPUT_DIR, "E1_gt", "table_size_noncoco_test.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def plot_summary(test, filename="fig_summary.png"):
    """
    主な条件の test の結果（fixed）を，COCO の物体と80種類以外の物体の hF と細かさの指標で並べた図を保存する．

    Args:
        test (pd.DataFrame): evaluate_selected の test の表．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    t = test[test.selection == "fixed"].set_index("condition").loc[list(CONDITIONS)]
    panels = [("coco_hF", "COCO の物体：hF"), ("noncoco_hF", "80種類以外：hF"), ("coco_finer_acc", "COCO の物体：細かくて正しい"),
              ("noncoco_name_acc", "80種類以外：名前の正解率"), ("noncoco_fine_acc", "80種類以外：正解以上に細かい"),
              ("class_acc", "80種類の名前の正解率（式5）")]
    colors = ["#C00000" if c == "crop" else "#7F7F7F" if c == "CLIP" or "CLIP" in c else
              "#4C72B0" if c.startswith("mix") else "#55A868" if c.startswith("switch") else "#DD8452" for c in t.index]
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    for ax, (col, title) in zip(axes.ravel(), panels):
        ax.barh(range(len(t)), t[col], color=colors)
        ax.axvline(t.loc["crop", col], color="#C00000", ls="--", lw=1)
        ax.set_yticks(range(len(t)), t.index, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title)
        lo = t[col].min()
        ax.set_xlim(max(0, lo - 0.05), t[col].max() + 0.02)
    fig.suptitle("ex024：Alpha-CLIP の入力（test，正解の箱，T = 1，τ = 0.05）．赤：crop（今の提案），橙：単独，緑：小さい箱だけ切り替え（B），青：混合（A），灰：CLIP を使う参考")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=130)
    plt.close(fig)


def train():
    """
    特徴を読み込み，全ての条件の格子を評価し，選んだ条件の test の結果，検定，大きさ別の表，図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(os.path.join(OUTPUT_DIR, "E1_gt"), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: load_sets(coco, splits, s) for s in SPLITS}
    pool = E19_TRAIN.EmbedderPool()
    feats = load_features(pool, coco, data)
    namers = {"alpha": load_namer(pool.get(INPUTS["crop"])), "clip": load_namer(pool.get(INPUTS["CLIP"]))}
    grid = run_grid(namers, feats, data)
    chosen = select(grid)
    save_json(chosen, os.path.join(OUTPUT_DIR, "E1_gt", "selected.json"))
    test, counts = evaluate_selected(namers, feats, data, chosen)
    cols = ["condition", "selection", "T", "tau", "coco_hF", "noncoco_hF", "avg_hF", "coco_finer_acc", "noncoco_name_acc",
            "noncoco_fine_acc", "class_acc"]
    print(test[cols].round(3).to_string())
    sig = significance(counts)
    print(sig[sig.b.str.endswith("(fixed)")].round(3).to_string())
    print(size_table(data).round(3).to_string())
    plot_summary(test)


if __name__ == "__main__":
    train()
