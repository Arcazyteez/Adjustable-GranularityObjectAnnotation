"""
ex046a：閾値を減らした形を，dev と test の入れ替えと厳しい許容幅で確かめる（order_089）．学習は行わない．

1. 2つの向き（dev_select：dev で選ぶ，test_select：dev と test を入れ替えて test で選ぶ）で，ex046 の eliminate（許容幅
   0.005）を行う．θ の探索結果は向きごとに OUTPUT_DIR/{向き}/ に置く．
2. model の removed_within で許容幅 0.005 と 0.003 の外せる部品を求め，adopted_removals（許容幅 0.003 で両方の向きで外せた
   部品）で採用する形を決める．
3. 採用した形と full を，両方の向きで評価し（選んだ分割で θ を選び，もう一方で評価），画像単位の対応のあるブートストラップ
   （1000回）で比べる．

実験条件の履歴：
- order_089：TOLS = 0.005，0.003，ADOPT_TOL = 0.003．
"""
import os

import pandas as pd

from data import OUTPUT_DIR, load_module
from model import ADOPT_TOL, TOLS, adopted_removals, removed_within

E17_MODEL, E17_TRAIN = load_module("ex017")[1], load_module("ex017")[2]
E19_DATA = load_module("ex019")[0]
E20_TRAIN = load_module("ex020")[2]
E26_TRAIN = load_module("ex026")[2]
E40_DATA = load_module("ex040")[0]
E46_MODEL, E46_TRAIN = load_module("ex046")[1], load_module("ex046")[2]
save_json = E17_TRAIN.save_json

SEED = 0
FOLDS = {"dev_select": False, "test_select": True}     # 向き → dev と test を入れ替えるか


def swap(d, flip):
    """
    分割の辞書の dev と test を入れ替える．

    Args:
        d (dict): "dev"，"test" を持つ辞書．
        flip (bool): 入れ替えるか．

    Returns:
        dict: 入れ替えた辞書（入れ替えないならそのまま）．
    """
    return {"dev": d["test"], "test": d["dev"]} if flip else d


def significance(a, b):
    """
    2つの形の差の検定（評価に使う分割，画像単位の対応のあるブートストラップ）．

    Args:
        a (dict): 基準の evaluate の戻り値．
        b (dict): 比べる evaluate の戻り値．

    Returns:
        list[dict]: 指標ごとの差と p 値．
    """
    ca, cb = a["counts"], b["counts"]
    return [{"metric": "coco_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco"], cb["coco"], "coco")},
            {"metric": "coco80_f1", **E26_TRAIN.paired_bootstrap_f(ca["coco80"], cb["coco80"], "coco")},
            {"metric": "open_f1", **E26_TRAIN.paired_bootstrap_f(ca["open"], cb["open"], "open")},
            {"metric": "sub_hF", **E20_TRAIN.paired_bootstrap_hf(ca["sub"], cb["sub"])}]


def train():
    """
    2つの向きで後ろ向きの削減を行い，採用の規則で形を決めて，両方の向きで full と比べる．
    """
    E17_MODEL.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coco = E19_DATA.load_coco()
    splits = E19_DATA.load_splits(coco)
    fine, noncoco = E40_DATA.load_instances(coco, splits)
    all_records = E46_TRAIN.build_all_records(coco, splits, None)
    paths, elim = {}, []
    for fold, flip in FOLDS.items():
        E46_TRAIN.OUTPUT_DIR = os.path.join(OUTPUT_DIR, fold)
        recs = {c: swap(r, flip) for c, r in all_records.items()}
        _, path = E46_TRAIN.eliminate(recs, swap(fine, flip), swap(noncoco, flip))
        elim.append(path.assign(fold=fold))
        ch = path[path.chosen & (path.step > 0)].sort_values("step")
        paths[fold] = list(zip(ch.removed, ch.max_drop))
    pd.concat(elim).to_csv(os.path.join(OUTPUT_DIR, "elimination.csv"), index=False)
    removable = {fold: {f"{t:g}": removed_within(p, t) for t in TOLS} for fold, p in paths.items()}
    adopt = adopted_removals(paths, ADOPT_TOL)
    state = {c: c not in adopt for c in E46_MODEL.COMPONENTS}
    full = {c: True for c in E46_MODEL.COMPONENTS}
    rows, sig = [], []
    for fold, flip in FOLDS.items():
        E46_TRAIN.OUTPUT_DIR = os.path.join(OUTPUT_DIR, fold)
        args = (swap(fine, flip), swap(noncoco, flip), ("dev", "test"))
        res = {name: E46_TRAIN.evaluate(st, swap(all_records[(st["P"], st["eta"], st["lam"])], flip), *args)
               for name, st in (("full", full), ("adopted", state))}
        rows += [{"fold": fold, "form": name, "state": E46_MODEL.state_name(st), "eval_split": "test" if not flip else "dev",
                  **res[name]["test"]} for name, st in (("full", full), ("adopted", state))]
        sig += [{"fold": fold, **r} for r in significance(res["full"], res["adopted"])]
    df, sig = pd.DataFrame(rows), pd.DataFrame(sig)
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    sig.to_csv(os.path.join(OUTPUT_DIR, "paired_bootstrap.csv"), index=False)
    save_json({"paths": {f: [[c, float(d)] for c, d in p] for f, p in paths.items()}, "removable": removable, "adopted_removals": adopt,
               "adopted_state": E46_MODEL.state_name(state), "adopt_tol": ADOPT_TOL}, os.path.join(OUTPUT_DIR, "decision.json"))
    print("削減の過程:", {f: [(c, round(d, 4)) for c, d in p] for f, p in paths.items()}, flush=True)
    print("外せる部品:", removable, flush=True)
    print("採用（許容幅 0.003，両方の向き）:", adopt, "→", E46_MODEL.state_name(state), flush=True)
    cols = ["fold", "form", "state", "eval_split", "kept_per_image", "f1", "coco80_f1", "open_f1", "sub_hF", "noncoco_name_acc"]
    print(df[cols].round(3).to_string(), flush=True)
    print(sig[["fold", "metric", "diff", "p_value"]].round(3).to_string(), flush=True)


if __name__ == "__main__":
    train()
