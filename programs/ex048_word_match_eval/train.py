"""
ex048：文字の一致の評価（緩い評価，order_091）．学習は行わない．

1. ex047 の τ ごとの箱の量と θ（dev の open F で選んだ値）を読み，残す箱を決める（式6，ex046 の全ての部品の形）．
2. 残した箱を正解に対応付ける（COCO の物体：ex021 の fine_metrics と同じ，80種類以外の物体：ex023 の pipeline_outputs）．
3. 物体ごとに厳しい評価と緩い評価（model の lenient_status）の判定を求め，名前の正解率を比べる．
   厳しい評価の正解率が ex026 の test_metrics（今までの評価）と一致することを確かめる．
4. 緩い評価で正しくなった語を数えて一覧にする（甘くしすぎの確認）．
5. τ ごとの厳しい評価と緩い評価の正解率を図にする．
6. 比較として，規則2つで直す前の元の語彙（ex040a の採用形，τ = 0.05）でも同じ評価をする（語義の取り違えが残っている語彙）．

実験条件の履歴：
- order_091：τ = ex047 の全ての τ（主な条件は 0.05），dev と test，ブートストラップ 1000回．比較に元の語彙（ex040a）．
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from data import OUTPUT_DIR, ex047_records, ex047_thetas, load_module, original_records, original_theta
from model import accuracy, bootstrap_ci, lenient_status, paired_diff_p

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_DATA, E20_TRAIN = load_module("ex020")[0], load_module("ex020")[2]
E23_TRAIN = load_module("ex023")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E29_MODEL = load_module("ex029")[1]
E40_DATA = load_module("ex040")[0]
save_json, box_iou, greedy_match = E17_TRAIN.save_json, E17_TRAIN.box_iou, E17_TRAIN.greedy_match

SEED = 0
SPLITS = ["dev", "test"]
MAIN_TAU = 0.05
EXPONENTS, DEDUP, MODE = (2, 1, 1, 1), "coco_label", "split"   # 式6 の指数，重複除去，θ の数（ex040 の JUDGE，ex046 の全ての部品）
TARGETS = {"coco": "COCO objects (fine names)", "noncoco": "non-COCO objects"}


def kept_scores(records, theta):
    """
    式6 の判定のスコア（0 以上なら残す）．

    Args:
        records (list[dict]): 箱の量．
        theta (tuple[float, float]): (θ_coco，θ_non)．

    Returns:
        list[np.ndarray]: 画像ごとのスコア．
    """
    return [np.asarray(E26_MODEL.effective_scores(r, E29_MODEL.judge_scores(r, EXPONENTS, DEDUP), theta[0], theta[1], MODE))
            for r in records]


def coco_rows(records, scores, fine):
    """
    COCO の物体（細かい正解のあるもの）ごとの出力（ex021 の fine_metrics と同じ対応付け）．

    Args:
        records (list[dict]): 箱の量．
        scores (list[np.ndarray]): kept_scores の戻り値．
        fine (dict): 画像ID → [(正解のインデックス，クラス，細かい正解の synset 名のリスト)]．

    Returns:
        list[dict]: "image_id"，"pred"，"word"，"cls"，"fines"．
    """
    rows = []
    for r, s in zip(records, scores):
        keep = np.where(s >= 0)[0]
        order = list(np.argsort(-r["det_scores"][keep], kind="stable"))
        pairs = {g: keep[p] for p, g in greedy_match(box_iou(r["boxes"][keep], r["gt_boxes"]), order).items()}
        for g, cls, fines in fine[r["image_id"]]:
            if not fines:
                continue
            k = pairs.get(g)
            pred, word = r["out_sub"][k] if k is not None else (None, "")
            rows.append({"image_id": r["image_id"], "pred": pred, "word": word, "cls": cls, "fines": tuple(fines)})
    return rows


def noncoco_rows(records, scores, noncoco):
    """
    80種類以外の物体ごとの出力（ex023 の pipeline_outputs と同じ対応付け）．

    Args:
        records (list[dict]): 箱の量．
        scores (list[np.ndarray]): kept_scores の戻り値．
        noncoco (dict): 画像ID → 正解（"synset"，"name"，"box"）のリスト．

    Returns:
        list[dict]: "image_id"，"pred"，"word"，"gt"，"gt_name"．
    """
    outs, _ = E23_TRAIN.pipeline_outputs(records, noncoco, scores, 0.0)
    rows = []
    for i, items in noncoco.items():
        for g, item in enumerate(items):
            pred, word = outs.get(i, {}).get(g, (None, ""))
            rows.append({"image_id": i, "pred": pred, "word": word, "gt": item["synset"], "gt_name": item["name"]})
    return rows


def judge_rows(rows, target):
    """
    物体ごとに厳しい評価と緩い評価の判定を付ける．

    Args:
        rows (list[dict]): coco_rows または noncoco_rows の戻り値．
        target (str): "coco" または "noncoco"．

    Returns:
        pd.DataFrame: rows に "strict"，"lenient"，"sense" を加えた表．
    """
    synsets = E20_DATA.class_synsets()
    out = []
    for row in rows:
        if target == "coco":
            fn = lambda p, row=row: E20_TRAIN.instance_score(p, list(row["fines"]), synsets[row["cls"]])["status"]
        else:
            fn = lambda p, row=row: E23_TRAIN.instance_score(p, row["gt"])["status"]
        strict, lenient, sense = lenient_status(fn, row["pred"], row["word"])
        out.append({**row, "strict": strict, "lenient": lenient, "sense": sense})
    return pd.DataFrame(out)


def summarize(df, tau, split, target):
    """
    厳しい評価と緩い評価の正解率，信頼区間，差の検定．

    Args:
        df (pd.DataFrame): judge_rows の戻り値．
        tau (float): τ．
        split (str): 分割．
        target (str): "coco" または "noncoco"．

    Returns:
        dict: 1行の指標．
    """
    s_ok, l_ok = df.strict.isin(["exact", "finer", "coarse_correct"]), df.lenient.isin(["exact", "finer", "coarse_correct"])
    named = df.pred.notna()
    lo, hi = bootstrap_ci(df.image_id.tolist(), l_ok.tolist(), seed=SEED)
    diff, p = paired_diff_p(df.image_id.tolist(), s_ok.tolist(), l_ok.tolist(), seed=SEED)
    return {"tau": tau, "split": split, "target": target, "n_objects": len(df), "n_named": int(named.sum()),
            "strict_acc": accuracy(df.strict.tolist()), "lenient_acc": accuracy(df.lenient.tolist()),
            "lenient_ci_low": lo, "lenient_ci_high": hi, "diff": diff, "p_value": p, "n_flipped": int((l_ok & ~s_ok).sum()),
            "strict_acc_named": float(s_ok[named].mean()) if named.any() else float("nan"),
            "lenient_acc_named": float(l_ok[named].mean()) if named.any() else float("nan")}


def flipped_words(df):
    """
    緩い評価で正しくなった物体の，出した語と意味の組ごとの数．

    Args:
        df (pd.DataFrame): judge_rows の戻り値（"target" 列を持つ）．

    Returns:
        pd.DataFrame: "target"，"word"，"pred"（出した意味），"sense"（正しい意味），"gt_example"，"count"．
    """
    ok = ["exact", "finer", "coarse_correct"]
    f = df[df.lenient.isin(ok) & ~df.strict.isin(ok)].copy()
    if f.empty:
        return pd.DataFrame(columns=["target", "word", "pred", "sense", "gt_example", "count"])
    f["gt_example"] = f.get("gt_name", pd.Series(index=f.index, dtype=object)).fillna(f.get("cls"))
    g = f.groupby(["target", "word", "pred", "sense"]).agg(gt_example=("gt_example", "first"), count=("image_id", "size"))
    return g.reset_index().sort_values(["target", "count"], ascending=[True, False])


def check_strict(records, scores, fine, noncoco, table):
    """
    厳しい評価の正解率が今までの評価（ex026 の test_metrics）と一致するか確かめる．

    Args:
        records (list[dict]): 箱の量．
        scores (list[np.ndarray]): kept_scores の戻り値．
        fine (dict): fine_instances．
        noncoco (dict): noncoco_instances．
        table (dict[str, pd.DataFrame]): 対象 → judge_rows の戻り値．

    Returns:
        dict: 今までの値と，この実験の厳しい評価の値．
    """
    m, _ = E26_TRAIN.test_metrics(records, scores, fine, noncoco)
    out = {"sub_naming_acc": m["sub_naming_acc"], "strict_coco": accuracy(table["coco"].strict.tolist()),
           "noncoco_name_acc": m["noncoco_name_acc"], "strict_noncoco": accuracy(table["noncoco"].strict.tolist())}
    assert abs(out["sub_naming_acc"] - out["strict_coco"]) < 1e-9, out
    assert abs(out["noncoco_name_acc"] - out["strict_noncoco"]) < 1e-9, out
    return out


def evaluate_records(records, theta, fine, noncoco):
    """
    1つの条件の物体ごとの厳しい評価と緩い評価の判定と，今までの評価との一致の確認．

    Args:
        records (list[dict]): 箱の量．
        theta (tuple[float, float]): (θ_coco，θ_non)．
        fine (dict): fine_instances（1つの分割）．
        noncoco (dict): noncoco_instances（1つの分割）．

    Returns:
        tuple[dict[str, pd.DataFrame], dict]: 対象 → judge_rows の戻り値，check_strict の戻り値．
    """
    scores = kept_scores(records, theta)
    table = {"coco": judge_rows(coco_rows(records, scores, fine), "coco"),
             "noncoco": judge_rows(noncoco_rows(records, scores, noncoco), "noncoco")}
    return table, check_strict(records, scores, fine, noncoco, table)


def plot_curves(summary, filename="fig_word_match.png"):
    """
    τ ごとの厳しい評価と緩い評価の名前の正解率（左：COCO の物体，右：80種類以外の物体）．

    Args:
        summary (pd.DataFrame): summarize の行の表．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (target, title) in zip(axes, TARGETS.items()):
        for split, ls in (("test", "-"), ("dev", ":")):
            d = summary[(summary.target == target) & (summary.split == split)].sort_values("tau")
            ax.plot(d.tau, d.strict_acc, ls, marker="o", color="C0", label=f"strict (meaning match, {split})")
            ax.plot(d.tau, d.lenient_acc, ls, marker="s", color="C3", label=f"lenient (word match, {split})")
            if split == "test":
                ax.fill_between(d.tau, d.lenient_ci_low, d.lenient_ci_high, color="C3", alpha=0.15)
        ax.set_xscale("log")
        ax.axvline(MAIN_TAU, color="k", lw=0.6, ls="--")
        ax.set_xlabel("τ (log scale)")
        ax.set_ylabel("naming accuracy")
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def plot_vocab_compare(summary, filename="fig_vocab_compare.png"):
    """
    元の語彙と今の語彙（rules）の，厳しい評価と緩い評価の名前の正解率（τ = MAIN_TAU，test，緩い評価に 95% 信頼区間）．

    Args:
        summary (pd.DataFrame): summarize の行の表（"vocab" 列を持つ）．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    d = summary[(summary.tau == MAIN_TAU) & (summary.split == "test")]
    for ax, (target, title) in zip(axes, TARGETS.items()):
        t = d[d.target == target].set_index("vocab").loc[["original", "rules"]]
        x = np.arange(len(t))
        ax.bar(x - 0.2, t.strict_acc, 0.4, color="C0", label="strict (meaning match)")
        ax.bar(x + 0.2, t.lenient_acc, 0.4, color="C3", label="lenient (word match)",
               yerr=[t.lenient_acc - t.lenient_ci_low, t.lenient_ci_high - t.lenient_acc], capsize=3)
        for xi, (a, b) in enumerate(zip(t.strict_acc, t.lenient_acc)):
            ax.text(xi - 0.2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
            ax.text(xi + 0.2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, ["original vocab", "rules vocab (now)"])
        ax.set_ylabel("naming accuracy")
        ax.set_title(f"{title} (τ = {MAIN_TAU:g}, test)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def plot_flipped(flips, filename, top=15):
    """
    緩い評価で正しくなった語の上位（τ = MAIN_TAU，test）．

    Args:
        flips (pd.DataFrame): flipped_words の戻り値．
        filename (str): 保存するファイル名．
        top (int): 表示する数．
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (target, title) in zip(axes, TARGETS.items()):
        d = flips[flips.target == target].head(top)[::-1]
        ax.barh([f"{w}  ({p} -> {s})" for w, p, s in zip(d.word, d.pred, d.sense)], d["count"], color="C3")
        ax.set_xlabel("objects that become correct")
        ax.set_title(f"{title} (τ = {MAIN_TAU:g}, test)")
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    τ・分割ごとに厳しい評価と緩い評価の名前の正解率を求め，語の一覧と図を保存する．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    thetas = ex047_thetas()
    rows, checks, main = [], [], {}
    for tau in tqdm(sorted(thetas, reverse=True), desc="τ", leave=False):
        for split in SPLITS:
            table, check = evaluate_records(ex047_records(tau, split), thetas[tau], fine[split], noncoco[split])
            checks.append({"vocab": "rules", "tau": tau, "split": split, **check})
            rows += [{"vocab": "rules", **summarize(t, tau, split, target)} for target, t in table.items()]
            if tau == MAIN_TAU:
                main[("rules", split)] = pd.concat([t.assign(target=target) for target, t in table.items()], ignore_index=True)
    theta, ref = original_theta()
    for split in SPLITS:
        table, check = evaluate_records(original_records(split), theta, fine[split], noncoco[split])
        checks.append({"vocab": "original", "tau": MAIN_TAU, "split": split, **check})
        rows += [{"vocab": "original", **summarize(t, MAIN_TAU, split, target)} for target, t in table.items()]
        main[("original", split)] = pd.concat([t.assign(target=target) for target, t in table.items()], ignore_index=True)
    assert abs(checks[-1]["sub_naming_acc"] - ref["sub_naming_acc"]) < 1e-9, (checks[-1], ref["sub_naming_acc"])
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(OUTPUT_DIR, "strict_check.csv"), index=False)
    for (vocab, split), df in main.items():
        df.drop(columns=["fines"]).to_csv(os.path.join(OUTPUT_DIR, f"objects_{vocab}_tau{MAIN_TAU:g}_{split}.csv"), index=False)
    flips = {v: flipped_words(main[(v, "test")]) for v in ("rules", "original")}
    for v, f in flips.items():
        f.to_csv(os.path.join(OUTPUT_DIR, f"flipped_words_{v}_tau{MAIN_TAU:g}_test.csv"), index=False)
    save_json({"main_tau": MAIN_TAU, "thetas": {f"{t:g}": list(v) for t, v in thetas.items()}}, os.path.join(OUTPUT_DIR, "config.json"))
    plot_curves(summary[summary.vocab == "rules"])
    plot_vocab_compare(summary)
    plot_flipped(flips["original"], "fig_flipped_words_original.png")
    plot_flipped(flips["rules"], "fig_flipped_words_rules.png")
    cols = ["vocab", "tau", "split", "target", "n_objects", "strict_acc", "lenient_acc", "lenient_ci_low", "lenient_ci_high", "diff", "p_value",
            "n_flipped", "strict_acc_named", "lenient_acc_named"]
    print(summary[cols].round(3).to_string(), flush=True)
    for v, f in flips.items():
        print(v, f.head(30).to_string(), sep="\n", flush=True)


if __name__ == "__main__":
    train()
