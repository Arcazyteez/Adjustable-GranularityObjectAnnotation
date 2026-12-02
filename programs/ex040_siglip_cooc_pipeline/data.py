"""
ex040：SigLIP との組み合わせと VG の共起の補正を全体の流れで評価するデータ（order_076）．

- 箱：ex030 と同じ OWLv2@50（ex019 の検出結果を予算50の閾値で絞ったもの）
- Alpha-CLIP ViT-B/16 の特徴：ex019 のキャッシュ（1枚ごとの計算時間を含む）
- SigLIP SO400M の特徴：本実験で箱の切り抜き画像から求め，DATASET_DIR にキャッシュする（1枚ごとの計算時間を含む）
- SigLIP の語の文の特徴と温度，VG の共起の回数：ex039 のキャッシュ
- 正解：ex020 の COCO の細かい正解，ex023 の LVIS の80種類以外の物体の正解
他の実験の data，model，train は名前が衝突するため，別名として読み込む．
"""
import functools
import importlib
import os
import sys
import time

import torch
from tqdm import tqdm

EX_NAME = "ex040_siglip_cooc_pipeline"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EX_NAME)
PROGRAM_DIRS = {"ex017": "ex017_coco_granular_annotation", "ex019": "ex019_coco_owl_alphaclip_wordnet",
                "ex020": "ex020_coco_owl_alphaclip_granularity", "ex021": "ex021_coco_owl_rejection",
                "ex023": "ex023_lvis_noncoco_naming", "ex026": "ex026_open_rejection_hybrid",
                "ex027": "ex027_person_part_suppression", "ex028": "ex028_person_part_pipeline",
                "ex029": "ex029_judge_score_combination", "ex030": "ex030_naming_accuracy",
                "ex035": "ex035_sam_vlm_granularity", "ex039": "ex039_alphaclip_naming_causes"}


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


def siglip_features(embedder, coco, boxes_by_image, split, save_every=50):
    """
    OWLv2@50 の箱の SigLIP の特徴（箱の切り抜き画像．途中から再開できるよう save_every 枚ごとに保存する）．

    Args:
        embedder: ex017 の OpenCLIPEmbedder（None ならキャッシュだけを読む）．
        coco (dict): load_coco の戻り値．
        boxes_by_image (dict[int, np.ndarray]): 画像ID → 箱（K×4）．
        split (str): 分割．
        save_every (int): 保存の間隔（枚）．

    Returns:
        dict[int, dict]: 画像ID → {"feats"（K×D，CPU），"time"（秒．切り抜きと特徴の計算）}．
    """
    e19 = load_module("ex019")[0]
    path = os.path.join(DATASET_DIR, f"feat_OWLv2_{split}_SigLIP-SO400M-384.pt")
    out = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    todo = [i for i in boxes_by_image if i not in out]
    if not todo:
        return out
    os.makedirs(DATASET_DIR, exist_ok=True)
    for k, i in enumerate(tqdm(todo, desc=f"SigLIP {split}", leave=False)):
        image = e19.load_image(coco, i)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        crops = [e19.make_crop(image, b) for b in boxes_by_image[i]]
        f = embedder.image_features(crops).cpu() if crops else torch.zeros(0, 1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out[i] = {"feats": f, "time": time.perf_counter() - start}
        if (k + 1) % save_every == 0 or k + 1 == len(todo):
            torch.save(out, path)
    return out
