"""
ex027：人の一部や持ち物の箱で person を下げる処理の評価（order_061）．

学習は行わない．正解の箱で，今の提案手法（Alpha-CLIP crop，T = 1，τ = 0.05）の名前の付け方に，model.py の処理を加えて比べる．
条件：処理なし（none）と，C ∈ {0.7, 0.8, 0.9}（包含率の下限）× A ∈ {0.3, 0.5, 0.7}（面積比の上限）× λ ∈ {0, 0.1, 0.3} の27通り．
dev の COCO の物体の hF と80種類以外の物体の hF の平均（avg_hF）が最大の条件を選び，test で1回だけ評価する．

指標（ex024 と同じ評価関数）：
- COCO の物体（test 912個）：hF，命名の正解率，細かくて正しい割合，人物の命名の正解率（悪影響の確認），80種類の名前の正解率（式5）
- 80種類以外の物体（test 2,687個）：hF，名前の正解率，正解以上に細かい割合，person と出力した割合
- 処理の対象になった箱の割合
差は画像単位の対応のあるブートストラップ（処理なしとの比較）で検定する．

実験条件の履歴：
- order_061：初版．C × A × λ の27通り（E1_gt）．
- order_062：箱自体の枠 person の確率の合計が G 以上なら処理しない条件を加えた（E2_gate）．
  C ∈ {0.8, 0.9} × A ∈ {0.5, 0.7} × λ ∈ {0, 0.1, 0.3} × G ∈ {0.1, 0.2, 0.3, 0.5, 0.7, 0.9, なし}（84通り．0.1〜0.3 は，悪影響を受けた人物の person の確率が0.5未満だったため実行中に追加）．`python train.py gate` で実行する．
"""
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import OUTPUT_DIR, load_module, person_boxes
from model import part_mask, person_like_mask, suppress_person

E17_DATA, E17_MODEL, E17_TRAIN = load_module("ex017")
E19_DATA, E19_MODEL, E19_TRAIN = load_module("ex019")
E20_DATA, E20_MODEL, E20_TRAIN = load_module("ex020")
E23_DATA, E23_MODEL, E23_TRAIN = load_module("ex023")
E24_DATA, E24_MODEL, E24_TRAIN = load_module("ex024")
save_json, safe_div = E17_TRAIN.save_json, E17_TRAIN.safe_div

SEED = 0
SPLITS = ["dev", "test"]
SETS = ["coco", "noncoco"]
EMB = "AlphaCLIP-ViT-B16_crop"
T, TAU = 1, 0.05
GRID_C, GRID_A, GRID_LAMBDA = [0.7, 0.8, 0.9], [0.3, 0.5, 0.7], [0.0, 0.1, 0.3]
CONDITIONS = {"none": None, **{f"C{c}_A{a}_L{lam}": (c, a, lam) for c, a, lam in itertools.product(GRID_C, GRID_A, GRID_LAMBDA)}}
GATE_C, GATE_A, GATE_LAMBDA, GATE_G = [0.8, 0.9], [0.5, 0.7], [0.0, 0.1, 0.3], [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, None]
GATE_CONDITIONS = {"none": None, **{f"C{c}_A{a}_L{lam}_G{g}": (c, a, lam, g)
                                    for c, a, lam, g in itertools.product(GATE_C, GATE_A, GATE_LAMBDA, GATE_G)}}
EXPERIMENT = "E1_gt"
PART_CATEGORIES = ["shoe", "shirt", "jersey", "trousers", "sock", "short_pants", "button", "napkin", "baseball_cap", "glove",
                   "hat", "jacket", "belt", "necklace", "watch", "sunglasses", "wristband", "bracelet"]


def result_dir(method, seed=SEED):
    """
    結果の保存先 outputs/ex027_person_part_suppression/{EXPERIMENT}/{条件}/{seed}/ を返す（作成する）．

    Args:
        method (str): 条件の名前．
        seed (int): seed．

    Returns:
        str: ディレクトリのパス．
    """
    d = os.path.join(OUTPUT_DIR, EXPERIMENT, method, str(seed))
    os.makedirs(d, exist_ok=True)
    return d


def load_probs(pool, coco, data):
    """
    正解の箱の語の確率（T = 1）を，(分割, 集合) ごとに求める．

    Args:
        pool: ex019 の EmbedderPool．
        coco (dict): load_coco の戻り値．
        data (dict[str, dict]): 分割 → ex024 の load_sets の戻り値．

    Returns:
        tuple[TreeNamer, dict]: 命名器，(分割, 集合) → 画像ID → 確率（K×W）．
    """
    namer = E24_MODEL.load_namer(pool.get(EMB))
    probs = {}
    for split in SPLITS:
        f = E19_TRAIN.cached_features(pool, coco, EMB, data[split]["coco"]["boxes"], f"gt_{split}")
        probs[(split, "coco")] = {i: E24_MODEL.word_probs(namer, f[i]["feats"], T) for i in data[split]["coco"]["boxes"]}
        g = E23_TRAIN.cached_gt_features(pool, coco, EMB, data[split]["noncoco"]["boxes"], split)
        probs[(split, "noncoco")] = {i: E24_MODEL.word_probs(namer, g[i], T) for i in data[split]["noncoco"]["boxes"]}
    return namer, probs


def condition_masses(namer, probs, data, params, person_words):
    """
    1つの条件で person を下げた確率から，枝の合計を求める．

    Args:
        namer (TreeNamer): 命名器．
        probs (dict): load_probs の確率．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        params (tuple | None): (C, A, λ) または (C, A, λ, G)．None なら処理しない．
        person_words (np.ndarray): 枠 person の語か（W，bool）．

    Returns:
        tuple[dict, dict]: (分割, 集合) → 画像ID → 枝の合計（K×N），(分割, 集合) → 処理の対象の箱の割合．
    """
    masses, rates = {}, {}
    for split, s in itertools.product(SPLITS, SETS):
        out, n_part, n_all = {}, 0, 0
        for i, p in probs[(split, s)].items():
            boxes = data[split][s]["boxes"][i]
            if params is not None and len(p):
                mask = part_mask(boxes, person_boxes(data[split], s, i), params[0], params[1])
                if len(params) > 3:
                    mask &= ~person_like_mask(p, person_words, params[3])
                p = suppress_person(p, mask, person_words, params[2])
                n_part += int(mask.sum())
            n_all += len(p)
            out[i] = E24_MODEL.subtree_masses(namer, p) if len(p) else np.zeros((0, len(namer.nodes)))
        masses[(split, s)], rates[(split, s)] = out, safe_div(n_part, n_all)
    return masses, rates


def extra_metrics(rows_coco, rows_non):
    """
    人物の命名の正解率（COCO の person の物体）と，80種類以外の物体で person と出力した割合を求める．

    Args:
        rows_coco (list[dict]): ex020 の evaluate の物体ごとの結果．
        rows_non (list[dict]): ex023 の evaluate の物体ごとの結果．

    Returns:
        dict: "coco_person_naming_acc"，"noncoco_rate_person"．
    """
    rc, rn = pd.DataFrame(rows_coco), pd.DataFrame(rows_non)
    person = rc[rc["class"] == "person"]
    ok = person.status.isin(["exact", "finer", "coarse_correct"]).mean() if len(person) else float("nan")
    return {"coco_person_naming_acc": float(ok), "noncoco_rate_person": float((rn.output == "person").mean())}


def evaluate_condition(namer, probs, data, name, params, person_words, keep=False):
    """
    1つの条件の dev と test の指標を求める．

    Args:
        namer (TreeNamer): 命名器．
        probs (dict): load_probs の確率．
        data (dict[str, dict]): 分割 → load_sets の戻り値．
        name (str): 条件の名前．
        params (tuple | None): (C, A, λ)．
        person_words (np.ndarray): 枠 person の語か．
        keep (bool): 物体ごとの結果と計数を保存するかどうか．

    Returns:
        tuple[list[dict], dict]: 分割ごとの行，(集合) → test の計数（N×3）．
    """
    masses, rates = condition_masses(namer, probs, data, params, person_words)
    rows, counts = [], {}
    for split in SPLITS:
        per_set, raw = {}, {}
        for s in SETS:
            m, c, r = E24_TRAIN.evaluate_set(namer, masses, data, split, s, TAU, keep=True)
            per_set[s], raw[s] = m | {"hF_ci95": E20_TRAIN.bootstrap_hf(c) if keep else None}, r
            if keep:
                d = result_dir(name)
                np.save(os.path.join(d, f"counts_{s}_{split}.npy"), c)
                pd.DataFrame(r).to_csv(os.path.join(d, f"rows_{s}_{split}.csv"), index=False)
                if split == "test":
                    counts[s] = c
        cacc = E24_TRAIN.class_accuracy(namer, masses, data, split)
        row = {"condition": name, "C": params[0] if params else None, "A": params[1] if params else None,
               "lambda": params[2] if params else None, "G": params[3] if params and len(params) > 3 else None, "split": split, **E24_TRAIN.flat_metrics(per_set, cacc),
               **extra_metrics(raw["coco"], raw["noncoco"]), **{f"part_rate_{s}": rates[(split, s)] for s in SETS}}
        if keep:
            row |= {f"{s}_hF_ci95": per_set[s]["hF_ci95"] for s in SETS}
            save_json(row, os.path.join(result_dir(name), f"metrics_{split}.json"))
        rows.append(row)
    return rows, counts


def category_table(names, filename="table_part_categories_test.csv"):
    """
    人が身に着けている物などのカテゴリごとに，80種類以外の物体の名前の正解率と person と出力した割合を，条件ごとに並べる（test）．

    Args:
        names (list[str]): 比べる条件の名前．
        filename (str): E1_gt 内のファイル名．

    Returns:
        pd.DataFrame: カテゴリ × 条件の表．
    """
    out = []
    for name in names:
        r = pd.read_csv(os.path.join(result_dir(name), "rows_noncoco_test.csv"))
        r = r[r.lvis_name.isin(PART_CATEGORIES)]
        r["correct"] = r.status.isin(["exact", "finer", "coarse_correct"])
        t = r.groupby("lvis_name").agg(n=("status", "size"), name_acc=("correct", "mean"),
                                       rate_person=("output", lambda x: (x == "person").mean()),
                                       top_output=("output", lambda x: x.value_counts().index[0]))
        out.append(t.add_prefix(f"{name}:"))
    df = pd.concat(out, axis=1).sort_values(f"{names[0]}:n", ascending=False)
    df.to_csv(os.path.join(OUTPUT_DIR, EXPERIMENT, filename))
    return df


def plot_summary(test, best, filename="fig_summary.png"):
    """
    処理なしと選んだ条件の test の主な指標を並べた図を保存する．

    Args:
        test (pd.DataFrame): test の表（"none" と選んだ条件）．
        best (str): 選んだ条件の名前．
        filename (str): OUTPUT_DIR 内のファイル名．
    """
    plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]
    t = test.set_index("condition")
    items = [("coco_hF", "COCO：hF"), ("coco_naming_acc", "COCO：命名の正解率"), ("coco_person_naming_acc", "COCO：人物の命名の正解率"),
             ("class_acc", "80種類の名前の正解率"), ("noncoco_hF", "80種類以外：hF"), ("noncoco_name_acc", "80種類以外：名前の正解率"),
             ("noncoco_fine_acc", "80種類以外：正解以上に細かい"), ("noncoco_rate_person", "80種類以外：person と出力")]
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(items))
    for j, (k, color, label) in enumerate([("none", "#C00000", "処理なし（今の提案）"), (best, "#4C72B0", f"person を下げる（{best}）")]):
        v = [t.loc[k, col] for col, _ in items]
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.38, color=color, label=label)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.38, vi + 0.01, f"{vi:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [lbl for _, lbl in items], rotation=20, ha="right")
    ax.set_ylabel("test")
    ax.set_title("ex027：人の一部や持ち物の箱で person を下げる（正解の箱，Alpha-CLIP crop，T = 1，τ = 0.05）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train(conditions=None):
    """
    全ての条件を dev と test で評価し，dev で選んだ条件と処理なしの test の結果，検定，カテゴリの表，図を保存する．

    Args:
        conditions (dict | None): 条件の名前 → 条件（None なら CONDITIONS）．
    """
    conditions = conditions or CONDITIONS
    E17_MODEL.set_seed(SEED)
    os.makedirs(os.path.join(OUTPUT_DIR, EXPERIMENT), exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    data = {s: E24_DATA.load_sets(coco, splits, s) for s in SPLITS}
    pool = E19_TRAIN.EmbedderPool()
    namer, probs = load_probs(pool, coco, data)
    person_words = np.array([namer.tree["frame"][n] == "person" for n in namer.word_nodes], bool)
    grid = []
    for name, params in conditions.items():
        rows, _ = evaluate_condition(namer, probs, data, name, params, person_words)
        grid += rows
    grid = pd.DataFrame(grid)
    grid.to_csv(os.path.join(OUTPUT_DIR, EXPERIMENT, "grid_all.csv"), index=False)
    dev = grid[(grid.split == "dev") & (grid.condition != "none")]
    best = dev.loc[dev.avg_hF.idxmax(), "condition"]
    save_json({"selected": best, "criterion": "dev avg_hF"}, os.path.join(OUTPUT_DIR, EXPERIMENT, "selected.json"))
    res, counts = {}, {}
    for name in ("none", best):
        rows, counts[name] = evaluate_condition(namer, probs, data, name, conditions[name], person_words, keep=True)
        res[name] = rows
    test = pd.DataFrame([r for v in res.values() for r in v if r["split"] == "test"])
    test.to_csv(os.path.join(OUTPUT_DIR, EXPERIMENT, "summary_test.csv"), index=False)
    sig = pd.DataFrame([{"a": "none", "b": best, "set": s, **E20_TRAIN.paired_bootstrap_hf(counts["none"][s], counts[best][s])}
                        for s in SETS])
    sig.to_csv(os.path.join(OUTPUT_DIR, EXPERIMENT, "paired_bootstrap_test.csv"), index=False)
    cols = ["condition", "split", "avg_hF", "coco_hF", "coco_naming_acc", "coco_finer_acc", "coco_person_naming_acc", "class_acc",
            "noncoco_hF", "noncoco_name_acc", "noncoco_fine_acc", "noncoco_rate_person", "part_rate_coco", "part_rate_noncoco"]
    print(grid.sort_values(["split", "avg_hF"], ascending=[True, False])[grid.split == "dev"][cols].head(8).round(3).to_string())
    print("選んだ条件：", best)
    print(test[cols].round(3).to_string())
    print(sig.round(3).to_string())
    print(category_table(["none", best]).round(3).to_string())
    plot_summary(test, best, "fig_summary.png" if EXPERIMENT == "E1_gt" else "fig_summary_gate.png")
    return best


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["gate"]:          # order_062：人らしい箱は処理しない条件
        EXPERIMENT = "E2_gate"
        train(GATE_CONDITIONS)
    else:
        train()
