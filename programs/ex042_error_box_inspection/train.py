"""
ex042：自動の評価で誤りとされた箱を目で確かめる（order_082）．学習は行わない．

1. collect：今の提案の test で残した箱から，群 A，B，C の箱を全て集める（LVIS の注釈がある画像のみ）．
2. sample：群ごとに GROUPS の数を無作為に選ぶ（seed 0）．
3. draw_sheets：箱ごとに，写真全体（赤：箱，緑：COCO の正解，青：LVIS の80種類以外の正解）と箱の拡大図を描き，
   10個ずつ一覧の画像にする．各箱には付けた名前と，IoU が最大の正解の名前を添える．
4. 目で見た判定は judgements.csv（Claude が一覧の画像を見て付ける）に保存し，summarize で群ごとの割合を求め，
   plot_summary で図にする（python train.py summary）．

実験条件の履歴：
- order_082：GROUPS = A 40，B 30，C 30，seed 0．
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from data import OUTPUT_DIR, load_module  # noqa: E402
from model import GROUPS, JUDGEMENTS, noncoco_group, sample  # noqa: E402

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E26_MODEL = load_module("ex026")[1]
E29_MODEL = load_module("ex029")[1]
E37_MODEL = load_module("ex037")[1]
E40_DATA, E40_TRAIN = load_module("ex040")[0], load_module("ex040")[2]
E40B_TRAIN = load_module("ex040b")[2]
E40D_MODEL, E40D_TRAIN = load_module("ex040d")[1], load_module("ex040d")[2]
E41_TRAIN = load_module("ex041")[2]

SEED = 0
SPLIT = "test"
PER_SHEET = 10
METHOD = E40D_MODEL.ADOPTED


def best_gt(box, gt_boxes, gt_names):
    """
    IoU が最大の正解の名前と IoU．

    Args:
        box (np.ndarray): 箱（4）．
        gt_boxes (np.ndarray): 正解の箱（G×4）．
        gt_names (list[str]): 正解の名前（G）．

    Returns:
        tuple[str, float]: 名前（正解が無ければ ""）と IoU．
    """
    if len(gt_boxes) == 0:
        return "", 0.0
    iou = E17_TRAIN.box_iou(np.asarray(box, np.float64)[None], np.asarray(gt_boxes, np.float64))[0]
    g = int(np.argmax(iou))
    return gt_names[g], float(iou[g])


def image_rows(record, scores, non):
    """
    1枚の画像の，群 A，B，C の箱と，数えるだけの80種類以外の名前の箱（T：名前も正しく当たる，O：COCO の物体に当たる）．

    Args:
        record (dict): 箱ごとの量．
        scores (np.ndarray): θ の後のスコア（K）．
        non (list[dict]): LVIS の80種類以外の正解．

    Returns:
        list[dict]: 箱ごとの "image_id"，"k"，"group"，"name"（付けた名前），"synset"，"box"，近い正解の名前と IoU．
    """
    nb = np.array([g["box"] for g in non], np.float64).reshape(-1, 4)
    gb = np.asarray(record["gt_boxes"], np.float64).reshape(-1, 4)
    kept = np.where(np.asarray(scores) >= 0)[0]
    coco_kept = [k for k in kept if record["coco_name"][k]]
    types = dict(zip(coco_kept, E41_TRAIN.image_errors(record, scores, nb)))
    rows = []
    for k in kept:
        box = np.asarray(record["boxes"][k], np.float64)
        syn, word = record["out_sub"][k]
        if record["coco_name"][k]:
            group = "A" if types.get(k) == "background" else None
        else:
            iou_n = E17_TRAIN.box_iou(box[None], nb)[0] if len(nb) else np.zeros(0)
            iou_c = E17_TRAIN.box_iou(box[None], gb)[0] if len(gb) else np.zeros(0)
            ok = np.array([bool(syn) and E37_MODEL.compatible(syn, g["synset"]) for g in non], bool)
            group = noncoco_group(iou_n, iou_c, ok)
        if group is None:
            continue
        cn, ci = best_gt(box, gb, list(record["gt_labels"]))
        nn, ni = best_gt(box, nb, [g["name"] for g in non])
        rows.append({"image_id": record["image_id"], "k": int(k), "group": group, "name": word or record["label"][k],
                     "synset": syn, "coarse": record["label"][k], "box": box.round(1).tolist(), "near_coco": cn, "near_coco_iou": round(ci, 2),
                     "near_noncoco": nn, "near_noncoco_iou": round(ni, 2)})
    return rows


def collect(noncoco):
    """
    今の提案の test で残した箱から，群 A，B，C の箱を全て集める（LVIS の注釈がある画像のみ）．

    Args:
        noncoco (dict): 画像ID → LVIS の80種類以外の正解．

    Returns:
        pd.DataFrame: 箱ごとの表．
    """
    exponents, dedup, mode = E40_TRAIN.JUDGE[:3]
    tc, tn = E40D_TRAIN.adopted_theta(METHOD)
    rows = []
    for r in E40B_TRAIN.load_records(METHOD, SPLIT):
        if r["image_id"] not in noncoco:
            continue
        s = E26_MODEL.effective_scores(r, E29_MODEL.judge_scores(r, exponents, dedup), tc, tn, mode)
        rows += image_rows(r, s, noncoco[r["image_id"]])
    return pd.DataFrame(rows)


def draw_box(ax_full, ax_crop, image, row, record, non):
    """
    1つの箱の写真全体と拡大図を描く．

    Args:
        ax_full: 写真全体の軸．
        ax_crop: 拡大図の軸．
        image (PIL.Image.Image): 写真．
        row (pd.Series): 箱の行．
        record (dict): 箱ごとの量（正解の箱）．
        non (list[dict]): LVIS の80種類以外の正解．
    """
    ax_full.imshow(image)
    for b in np.asarray(record["gt_boxes"]).reshape(-1, 4):
        ax_full.add_patch(patches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=0.6))
    for g in non:
        b = g["box"]
        ax_full.add_patch(patches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="deepskyblue", lw=0.6))
    x0, y0, x1, y1 = row.box
    ax_full.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=1.6))
    pad = 0.25 * max(x1 - x0, y1 - y0, 20)
    w, h = image.size
    ax_crop.imshow(image.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))))
    ax_crop.add_patch(patches.Rectangle((x0 - max(0, x0 - pad), y0 - max(0, y0 - pad)), x1 - x0, y1 - y0, fill=False, ec="red", lw=1.6))
    ax_full.set_title(f"#{row.idx} [{row.group}] pred: {row['name']} ({row.coarse})", fontsize=7, loc="left")
    ax_crop.set_title(f"COCO: {row.near_coco} {row.near_coco_iou:.2f} / LVIS: {row.near_noncoco} {row.near_noncoco_iou:.2f}",
                      fontsize=6, loc="left")
    for a in (ax_full, ax_crop):
        a.axis("off")


def draw_sheets(picked, coco, noncoco):
    """
    選んだ箱を10個ずつ一覧の画像にする（sheets/sheet_{n:02}.png）．

    Args:
        picked (pd.DataFrame): sample の戻り値（"idx" の列を持つ）．
        coco (dict): load_coco の戻り値．
        noncoco (dict): 画像ID → LVIS の80種類以外の正解．
    """
    d = os.path.join(OUTPUT_DIR, "sheets")
    os.makedirs(d, exist_ok=True)
    records = {r["image_id"]: r for r in E40B_TRAIN.load_records(METHOD, SPLIT)}
    for n in tqdm(range(0, len(picked), PER_SHEET), desc="一覧", leave=False):
        part = picked.iloc[n:n + PER_SHEET]
        fig, axes = plt.subplots(5, 4, figsize=(13, 16), gridspec_kw={"width_ratios": [1.4, 1, 1.4, 1]})
        for a in axes.ravel():
            a.axis("off")
        for j, (_, row) in enumerate(part.iterrows()):
            ax = axes[j // 2, (j % 2) * 2: (j % 2) * 2 + 2]
            image = E19_DATA.load_image(coco, int(row.image_id))
            draw_box(ax[0], ax[1], image, row, records[int(row.image_id)], noncoco.get(int(row.image_id), []))
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"sheet_{n // PER_SHEET:02d}.png"), dpi=110)
        plt.close(fig)


def summarize(picked, judgements, population):
    """
    群ごとの目で見た判定の割合と，群の全体の数への引き伸ばし．

    Args:
        picked (pd.DataFrame): 選んだ箱．
        judgements (pd.DataFrame): "idx"，"judgement"，"reason"．
        population (pd.Series): 群 → 全体の箱の数．

    Returns:
        pd.DataFrame: 群・判定ごとの数，割合，全体の箱の数の見積もり．
    """
    m = picked.merge(judgements, on="idx")
    rows = []
    for g in GROUPS:
        d = m[m.group == g]
        for j in JUDGEMENTS:
            c = int((d.judgement == j).sum())
            rows.append({"group": g, "judgement": j, "count": c, "ratio": c / max(len(d), 1),
                         "estimated_boxes": c / max(len(d), 1) * population.get(g, 0)})
    return pd.DataFrame(rows)


def plot_summary(summary, filename="fig_summary.png"):
    """
    群ごとの目で見た判定の割合（積み上げの横棒）．

    Args:
        summary (pd.DataFrame): summarize の戻り値．
        filename (str): 保存するファイル名．
    """
    names = {"A": "A: COCO name, background", "B": "B: non-COCO name, no GT", "C": "C: non-COCO name, wrong name"}
    colors = {"real_error": "#c0392b", "part_or_loc": "#e67e22", "unclear": "#95a5a6", "near_name": "#2980b9", "unannotated": "#27ae60"}
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for i, g in enumerate(GROUPS):
        left = 0.0
        for j in colors:
            v = float(summary[(summary.group == g) & (summary.judgement == j)].ratio.iloc[0])
            ax.barh(i, v, left=left, color=colors[j], label=j if i == 0 else None)
            if v >= 0.05:
                ax.text(left + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white", fontsize=8)
            left += v
    ax.set_yticks(range(len(GROUPS)), [names[g] for g in GROUPS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("ratio of inspected boxes")
    ax.legend(fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train(stage):
    """
    stage = "sheets"：箱を集めて選び，一覧の画像を作る．stage = "summary"：judgements.csv から割合を求める．

    Args:
        stage (str): "sheets" または "summary"．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    _, noncoco = E40_DATA.load_instances(coco, splits)
    all_path, pick_path = os.path.join(OUTPUT_DIR, "candidates.csv"), os.path.join(OUTPUT_DIR, "picked.csv")
    if stage == "sheets":
        table = collect(noncoco[SPLIT])
        table.to_csv(all_path, index=False)
        picked = sample(table, SEED)
        picked.insert(0, "idx", np.arange(len(picked)))
        picked.to_csv(pick_path, index=False)
        print(table.group.value_counts().sort_index().to_string(), flush=True)  # T，O は数えるだけで選ばない
        print("LVIS の注釈がある test の画像:", sum(i in noncoco[SPLIT] for i in splits[SPLIT]), flush=True)
        draw_sheets(picked, coco, noncoco[SPLIT])
        return
    table, picked = pd.read_csv(all_path), pd.read_csv(pick_path)
    summary = summarize(picked, pd.read_csv(os.path.join(OUTPUT_DIR, "judgements.csv")), table.group.value_counts())
    summary.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    print(summary.round(3).to_string(), flush=True)
    plot_summary(summary)


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else "sheets")
