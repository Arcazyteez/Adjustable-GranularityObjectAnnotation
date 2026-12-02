"""
ex043：語の木の語義を直して今の提案を評価し直すデータ（order_083）．

- 語の木：ex020 の build_tree と同じ作り方で，語の Synset を model の remap_words で直したもの（DATASET_DIR/vg_tree_fixed.json）
- LVIS のカテゴリの名前と別名：ex018 の LVIS_PATH
- 箱，Alpha-CLIP の特徴，正解：ex040 と同じ．語の文の特徴，語の偏りの補正，VG の共起の表は直した木で作り直す
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import json
import importlib
import os
import sys


EX_NAME = "ex043_vocab_sense_fix"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex019": "ex019_coco_owl_alphaclip_wordnet",
                "ex020": "ex020_coco_owl_alphaclip_granularity", "ex021": "ex021_coco_owl_rejection",
                "ex023": "ex023_lvis_noncoco_naming", "ex026": "ex026_open_rejection_hybrid",
                "ex027": "ex027_person_part_suppression", "ex028": "ex028_person_part_pipeline",
                "ex029": "ex029_judge_score_combination", "ex030": "ex030_naming_accuracy",
                "ex035": "ex035_sam_vlm_granularity", "ex039": "ex039_alphaclip_naming_causes", "ex040": "ex040_siglip_cooc_pipeline",
                "ex040a": "ex040a_alphaclip_cooc_noncoco",
                "ex040b": "ex040b_alphaclip_cooc_theta_keep",
                "ex040d": "ex040d_adopted_coco80_eval",
                "ex037": "ex037_theta_stage_fix", "ex041": "ex041_dedup_box_choice",
                "ex018": "ex018_owl_region_check"}


@functools.lru_cache(maxsize=None)
def load_module(experiment):
    """
    他の実験の data，model，train モジュールを読み込む（一時的に sys.modules から外して読み込み，後で戻す）．

    Args:
        experiment (str): PROGRAM_DIRS のキー．

    Returns:
        tuple[module, module, module]: data，model，train．
    """
    names = ("data", "model", "train")
    path = os.path.join(PROJECT_ROOT, "programs", PROGRAM_DIRS[experiment])
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, path)
    try:
        modules = tuple(importlib.import_module(n) for n in names)
    finally:
        sys.path.remove(path)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    return modules


def load_instances(coco, splits):
    """
    COCO の物体の細かい正解と，80種類以外の物体の正解を読み込む．

    Args:
        coco (dict): ex019 の load_coco の戻り値．
        splits (dict[str, list[int]]): 分割．

    Returns:
        tuple[dict, dict]: 分割 → fine_instances の戻り値，分割 → noncoco_instances の戻り値．
    """
    return load_module("ex035")[0].load_instances(coco, splits)



def own_model():
    """
    本実験（ex043）の model モジュール（他の実験から読み込まれたときも，同じディレクトリの model.py を読む）．

    Returns:
        module: model モジュール．
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("ex043_model", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lvis_names():
    """
    LVIS のカテゴリの名前と別名（正規化）→ Synset 名の集合．

    Returns:
        dict[str, set[str]]: 名前 → Synset 名の集合．
    """
    norm = own_model().norm
    with open(load_module("ex018")[0].LVIS_PATH) as f:
        cats = json.load(f)["categories"]
    out = {}
    for c in cats:
        for name in [c["name"]] + c.get("synonyms", []):
            out.setdefault(norm(name), set()).add(c["synset"])
    return out


def build_fixed_tree():
    """
    語の Synset を直した語の木（ex020 の build_tree と同じ作り方．DATASET_DIR にキャッシュする）．

    Returns:
        tuple[dict, pd.DataFrame]: ex020 の build_tree と同じ形式の木，直した語の一覧．
    """
    import pandas as pd
    remap_words = own_model().remap_words
    path, cpath = os.path.join(DATASET_DIR, "vg_tree_fixed.json"), os.path.join(DATASET_DIR, "sense_changes.csv")
    if os.path.exists(path) and os.path.exists(cpath):
        return json.load(open(path)), pd.read_csv(cpath)
    e20 = load_module("ex020")[0]
    words = e20.vg_vocab()
    words.update({s: c for c, s in e20.class_synsets().items()})
    words, counts, changes = remap_words(words, e20.vg_counts()["counts"], e20.class_synsets(), lvis_names())
    frame = {s: e20.assign_frame(s) for s in words}
    parent = {}
    for s in words:
        cands = [(d, e20.wn.synset(a).min_depth(), -counts.get(a, 0), a) for a, d in e20.hypernym_distances(s).items()
                 if a != s and a in words and frame[a] == frame[s]]
        parent[s] = min(cands)[3] if cands else f"frame:{frame[s]}"
    frames = [f"frame:{f}" for f in [*e20.FRAMES, e20.OTHER_FRAME]]
    tree = {"nodes": frames + sorted(words), "words": {**dict.fromkeys(frames), **words},
            "synset": {**{f"frame:{k}": v[0] for k, v in e20.FRAMES.items()}, f"frame:{e20.OTHER_FRAME}": None, **{s: s for s in words}},
            "parent": {**dict.fromkeys(frames, "root"), **parent}, "frame": {**{f: f[6:] for f in frames}, **frame}}
    depth = {}

    def node_depth(n):
        """ノードの根からの段数を求める（枠は1）．"""
        if n not in depth:
            depth[n] = 1 if tree["parent"][n] == "root" else node_depth(tree["parent"][n]) + 1
        return depth[n]
    tree["depth"] = {n: node_depth(n) for n in tree["nodes"]}
    os.makedirs(DATASET_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(tree, f)
    changes = pd.DataFrame(changes).sort_values("vg_count", ascending=False)
    changes.to_csv(cpath, index=False)
    return tree, changes
