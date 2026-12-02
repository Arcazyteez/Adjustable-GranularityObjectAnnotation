"""
ex046：今の提案の閾値を減らす（後ろ向きの削減，order_088）．学習は行わない．

1. ex044a の rules のキャッシュを本実験にコピーし，ex043 の Context を rules 語彙で作る．
2. 名前付けの部品（P，eta，lam）の組ごとに箱ごとの量を作る（image_quantities．ex040a の image_quantities を部品ごとに外せる形に
   したもの）．80種類の名前との整合（ex045）のための選び直しの名前（alt_*）も記録する．全ての部品を使う形が ex044a の rules と
   同じ名前になることを確かめる．
3. 式6 の部品（E：指数，Theta：θ の数）は評価のときに切り替える（evaluate）．θ は dev の open F で選ぶ．
4. model の choose_removal で後ろ向きの削減を dev だけで行い，最後の形を test で1回だけ評価して full と比べる
   （画像単位の対応のあるブートストラップ，1000回）．最後の形に整合（κ = τ）を加えた形も示す．

実験条件の履歴：
- order_088：TOL = 0.005，METRICS = open F，hF，COCO F80，τ = 0.05，N_THETA = 15，rules 語彙．
"""
import itertools
import json
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import DATASET_DIR, OUTPUT_DIR, PROJECT_ROOT, load_file_module, load_module
from model import COMPONENTS, METRICS, TOL, choose_removal, max_drop, state_name

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_MODEL, E26_TRAIN = load_module("ex026")[1], load_module("ex026")[2]
E28_MODEL = load_module("ex028")[1]
E29_MODEL = load_module("ex029")[1]
E30_MODEL, E30_TRAIN = load_module("ex030")[1], load_module("ex030")[2]
E39_MODEL = load_module("ex039")[1]
E40_DATA, E40_MODEL, E40_TRAIN = load_module("ex040")
# 依存の深い実験は data・model・train を全て読み込むとメモリが足りないため，必要な model.py だけを読み込む
E40A_MODEL = load_file_module("ex040a")
E40D_MODEL = load_file_module("ex040d")
E45_MODEL = load_file_module("ex045")
E43_TRAIN = load_module("ex043")[2]
save_json = E17_TRAIN.save_json

SEED = 0
SPLITS = ["dev", "test"]
TAU, RULE = E40_TRAIN.TAU, E40_TRAIN.RULE
N_THETA = 15
FULL_VALUES = {"eta": E30_TRAIN.SPLIT_FINE[1], "lam": 0.25, "E": (2, 1, 1, 1)}
DEDUP = E40_TRAIN.JUDGE[1]
RULES_DIR = os.path.join(PROJECT_ROOT, "datasets", "ex044a_vocab_simple_rules", "rules")
CACHE_FILES = ["text_single.pt", "text_templates.pt", "text_templates_synonyms.pt", "vg_cooc.npz"]


def with_alternatives(e30):
    """
    ex030 の quantities_split を包み，80種類の名前との整合のための選び直しの名前（"alt_*"）も返す（ex045 の with_alternatives と同じ）．

    Args:
        e30 (module): ex030 の model モジュール．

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
            cache[id(namer)] = (pos, node_of, {s: E45_MODEL.branch_positions(namer.children, pos, s) for s in coco})
        pos, node_of, branches = cache[id(namer)]
        mass = e30.quantities(namer, p_fine, tau, rule)["mass"]
        needed, outs, fm, cn = np.zeros(k, bool), [], np.zeros(k, np.float32), np.zeros(k, bool)
        for b in range(k):
            c = node_of[q["label"][b]]
            needed[b] = not E45_MODEL.in_branch(namer.tree["parent"], q["out_sub"][b][0], c)
            j = E45_MODEL.restricted_choice(mass[b], branches[c], namer.depth, tau, pos[c])
            out = e30.E20_TRAIN.node_outputs(namer, [namer.nodes[j]])[0]
            outs.append(out)
            fm[b], cn[b] = mass[b, j], e30.E26_MODEL.is_coco_name(out[0], coco)
        return q | {"alt_needed": needed, "alt_out_sub": outs, "alt_fine_mass": fm, "alt_coco_name": cn}
    return wrapped


def image_quantities(ctx, wrapped, naming, i, boxes, scores, split):
    """
    1枚の写真の箱ごとの量（名前付けの部品を切り替えられる ex040a の image_quantities）．

    Args:
        ctx: ex043 の Context．
        wrapped (callable): with_alternatives で包んだ quantities_split．
        naming (tuple[bool, bool, bool]): (P，eta，lam) を使うか．
        i (int): 画像ID．
        boxes (np.ndarray): 箱（n×4）．
        scores (np.ndarray): OWLv2 のスコア（n）．
        split (str): 分割．

    Returns:
        dict: 箱ごとの量（"alt_*" を含む）．
    """
    use_p, use_eta, use_lam = naming
    n, namer = len(boxes), ctx.namer
    if n == 0:
        q = wrapped(namer, np.zeros((0, len(namer.word_nodes))), np.zeros((0, len(namer.word_nodes))), TAU, RULE)
        q.pop("mass")
        return q
    f = ctx.alpha_feats[split][i]["feats"][:n]
    fine_prompt = E30_TRAIN.SPLIT_FINE[0]
    p = {pr: ctx.namers[pr].softmax(ctx.namers[pr].cosine(f), 1.0) for pr in ("single", fine_prompt)}
    q0 = E30_MODEL.quantities(namer, p["single"], TAU, "none")
    refs = E28_MODEL.reference_persons(boxes, q0["label"], q0["coco_mass"] * scores, ctx.th)
    pc = p["single"]
    pf = E30_MODEL.calibrate(p[fine_prompt], ctx.prior[fine_prompt], FULL_VALUES["eta"] if use_eta else 0.0)
    if use_p:
        pc, pf = E30_TRAIN.apply_person(pc, boxes, refs, ctx.pw), E30_TRAIN.apply_person(pf, boxes, refs, ctx.pw)
    if use_lam:
        before = E30_MODEL.quantities_split(namer, pc, pf, TAU, RULE)
        classes = E40_MODEL.context_classes(before["label"], before["coco_mass"], scores, ctx.th, ctx.coco_names)
        pf = E40A_MODEL.gated_fine_probs(pf, E39_MODEL.cooc_prior(ctx.C, ctx.N, classes), FULL_VALUES["lam"], before["coco_name"])
    q = wrapped(namer, pc, pf, TAU, RULE)
    q.pop("mass")
    return q


def naming_name(naming):
    """
    名前付けの部品の組の名前．

    Args:
        naming (tuple[bool, bool, bool]): (P，eta，lam)．

    Returns:
        str: 例 "P1_eta1_lam1"．
    """
    return "_".join(f"{c}{int(v)}" for c, v in zip(("P", "eta", "lam"), naming))


def build_all_records(coco, splits, tree):
    """
    名前付けの部品の全ての組（8通り）の箱ごとの量（DATASET_DIR にキャッシュする）．

    Args:
        coco (dict): load_coco の戻り値．
        splits (dict): 分割．
        tree (dict): rules 語彙の木．

    Returns:
        dict[tuple, dict[str, list[dict]]]: 部品の組 → 分割 → 箱の量．
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    for f in CACHE_FILES:
        if not os.path.exists(os.path.join(DATASET_DIR, f)):
            shutil.copy(os.path.join(RULES_DIR, f), DATASET_DIR)
    combos = list(itertools.product([True, False], repeat=3))
    paths = {(c, s): os.path.join(DATASET_DIR, f"records_{naming_name(c)}_{s}.pt") for c in combos for s in SPLITS}
    if not all(os.path.exists(p) for p in paths.values()):
        E43_TRAIN.DATASET_DIR = DATASET_DIR
        ctx = E43_TRAIN.Context(coco, splits, tree)
        wrapped = with_alternatives(E30_MODEL)
        for (c, s), path in tqdm(paths.items(), desc="部品の組", leave=False):
            if os.path.exists(path):
                continue
            out = []
            for i, (boxes, scores) in ctx.boxes(s).items():
                gt_boxes, gt_labels = E19_DATA.gt_instances(coco, i)
                out.append({"image_id": i, "gt_boxes": gt_boxes, "gt_labels": gt_labels, "boxes": boxes, "det_scores": scores,
                            "det": np.array(["OWLv2"] * len(boxes)), **image_quantities(ctx, wrapped, c, i, boxes, scores, s)})
            torch.save(out, path)
        del ctx
        torch.cuda.empty_cache()
    return {c: {s: torch.load(paths[(c, s)], weights_only=False) for s in SPLITS} for c in combos}


def check_full(records):
    """
    全ての部品を使う形の名前が ex044a の rules と同じかを確かめる．

    Args:
        records (dict[str, list[dict]]): 全ての部品を使う形の箱の量．

    Returns:
        float: 名前が一致した箱の割合（dev と test）．
    """
    same = total = 0
    for s in SPLITS:
        ref = torch.load(os.path.join(RULES_DIR, f"records_adopted_{s}.pt"), weights_only=False)
        for a, b in zip(records[s], ref):
            same += sum(x[0] == y[0] for x, y in zip(a["out_sub"], b["out_sub"]))
            total += len(b["out_sub"])
    return same / total


def evaluate(state, records, fine, noncoco, splits=("dev",), consistency=False):
    """
    1つの状態で θ を dev の open F で選び，指標を求める（θ の探索結果は OUTPUT_DIR/{状態}/ にキャッシュする）．

    Args:
        state (dict[str, bool]): 部品 → 使うか．
        records (dict[str, list[dict]]): 名前付けの部品の組に対応する箱の量．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．
        splits (tuple[str]): 指標を求める分割．
        consistency (bool): 80種類の名前との整合（κ = τ）を取るか．

    Returns:
        dict: "theta_coco"，"theta_non"，分割 → 指標，"counts"（test のとき）．
    """
    name = state_name(state) + ("+C" if consistency else "")
    exponents = FULL_VALUES["E"] if state["E"] else (1, 1, 1, 1)
    mode = "split" if state["Theta"] else "single"
    recs = {s: (E45_MODEL.apply_consistency(records[s], TAU)[0] if consistency else records[s]) for s in SPLITS}
    raw = {s: [E29_MODEL.judge_scores(r, exponents, DEDUP) for r in recs[s]] for s in SPLITS}
    d = os.path.join(OUTPUT_DIR, name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "theta_search_dev.csv")
    if os.path.exists(path):
        curve = pd.read_csv(path)
    else:
        E26_TRAIN.N_THETA = N_THETA
        curve = E26_TRAIN.theta_search(recs["dev"], raw["dev"], noncoco["dev"], mode)
        curve.to_csv(path, index=False)
    b = curve.loc[curve.open_f1.idxmax()]
    res = {"theta_coco": float(b.theta_coco), "theta_non": float(b.theta_non)}
    for split in splits:
        s = [E26_MODEL.effective_scores(r, x, b.theta_coco, b.theta_non, mode) for r, x in zip(recs[split], raw[split])]
        m, counts = E26_TRAIN.test_metrics(recs[split], s, fine[split], noncoco[split])
        m80, c80 = E26_TRAIN.coco_f1(recs[split], E40D_MODEL.coco80_scores(recs[split], s))
        m |= {f"coco80_{k}": m80[k] for k in ("precision", "recall", "f1")}
        save_json({"state": name, "split": split, **res, **m}, os.path.join(d, f"metrics_{split}.json"))
        res[split] = m
        if split == "test":
            res["counts"] = counts | {"coco80": c80}
    return res


def eliminate(all_records, fine, noncoco):
    """
    dev だけで後ろ向きの削減を行う．

    Args:
        all_records (dict): build_all_records の戻り値．
        fine (dict): 分割 → fine_instances．
        noncoco (dict): 分割 → noncoco_instances．

    Returns:
        tuple[dict[str, bool], pd.DataFrame]: 最後の状態，各段で試した状態の dev の指標．
    """
    state = {c: True for c in COMPONENTS}
    recs = lambda st: all_records[(st["P"], st["eta"], st["lam"])]
    full = evaluate(state, recs(state), fine, noncoco)["dev"]
    rows = [{"step": 0, "removed": "", "state": state_name(state), "max_drop": 0.0, "chosen": True, **{m: full[m] for m in METRICS}}]
    step = 0
    while any(state.values()):
        step += 1
        cands = {}
        for c in [c for c in COMPONENTS if state[c]]:
            st = state | {c: False}
            cands[c] = evaluate(st, recs(st), fine, noncoco)["dev"]
        pick = choose_removal(cands, full)
        rows += [{"step": step, "removed": c, "state": state_name(state | {c: False}), "max_drop": max_drop(m, full), "chosen": c == pick,
                  **{k: m[k] for k in METRICS}} for c, m in cands.items()]
        print(f"段 {step}：", {c: round(max_drop(m, full), 4) for c, m in cands.items()}, "→ 外す:", pick, flush=True)
        if pick is None:
            break
        state = state | {pick: False}
    return state, pd.DataFrame(rows)


def plot_summary(path, test, filename="fig_summary.png"):
    """
    （a）削減の各段で選んだ状態の dev の指標，（b）full・最後の形・最後の形＋整合の test の指標．

    Args:
        path (pd.DataFrame): eliminate の各段の行．
        test (pd.DataFrame): 状態ごとの test の指標．
        filename (str): 保存するファイル名．
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.3, 2]})
    ch = path[path.chosen].sort_values("step")
    for m in METRICS:
        axes[0].plot(ch.step, ch[m], "o-", label=m)
    axes[0].set_xticks(ch.step, [s.replace("+", "\n") for s in ch.state], fontsize=6)
    axes[0].set_title(f"(a) backward elimination on dev (tol {TOL})")
    axes[0].legend(fontsize=8)
    cols = (("f1", "COCO F"), ("coco80_f1", "COCO F80"), ("open_f1", "open F"), ("sub_hF", "hF"),
            ("noncoco_recall", "non-COCO covered"), ("noncoco_name_acc", "non-COCO name"))
    w = 0.8 / len(test)
    for j, (_, r) in enumerate(test.iterrows()):
        axes[1].bar(np.arange(len(cols)) + (j - (len(test) - 1) / 2) * w, [r[c] for c, _ in cols], w, label=r["state"])
    axes[1].set_xticks(np.arange(len(cols)), [n for _, n in cols])
    axes[1].set_title("(b) test")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)


def train():
    """
    部品の組ごとの箱の量を作り，dev で後ろ向きの削減を行い，最後の形を test で full と比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tree = json.load(open(os.path.join(RULES_DIR, "vg_tree.json")))
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    all_records = build_all_records(coco, splits, tree)
    agree = check_full(all_records[(True, True, True)])
    print(f"全ての部品を使う形と ex044a の rules の名前の一致: {agree:.4f}", flush=True)
    final, path = eliminate(all_records, fine, noncoco)
    path.to_csv(os.path.join(OUTPUT_DIR, "elimination_dev.csv"), index=False)
    full = {c: True for c in COMPONENTS}
    recs = lambda st: all_records[(st["P"], st["eta"], st["lam"])]
    results = {"full": evaluate(full, recs(full), fine, noncoco, SPLITS),
               "final": evaluate(final, recs(final), fine, noncoco, SPLITS),
               "final+C": evaluate(final, recs(final), fine, noncoco, SPLITS, consistency=True)}
    names = {"full": state_name(full), "final": state_name(final), "final+C": state_name(final) + "+C"}
    df = pd.DataFrame([{"which": k, "state": names[k], "split": s, "theta_coco": r["theta_coco"], "theta_non": r["theta_non"], **r[s]}
                       for k, r in results.items() for s in SPLITS])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    rows = []
    for k in ("final", "final+C"):
        ca, cb = results["full"]["counts"], results[k]["counts"]
        rows += [{"vs_full": k, "metric": "coco_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco")},
                 {"vs_full": k, "metric": "coco80_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco")},
                 {"vs_full": k, "metric": "open_f1", **E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open")},
                 {"vs_full": k, "metric": "sub_hF", **E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"])}]
    sig = pd.DataFrame(rows)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap_test.csv"), index=False)
    save_json({"final_state": final, "final_name": names["final"], "full_name_agreement_with_ex044a": agree, "tol": TOL, "metrics": METRICS},
              os.path.join(OUTPUT_DIR, "final.json"))
    cols = ["which", "state", "split", "kept_per_image", "f1", "coco80_f1", "open_f1", "sub_hF", "sub_naming_acc", "noncoco_recall",
            "noncoco_name_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["vs_full", "metric", "diff", "p_value"]].round(3).to_string(), flush=True)
    plot_summary(path, df[df.split == "test"].reset_index(drop=True))


if __name__ == "__main__":
    train()
