"""ex031（order_066）の Alpha-CLIP ViT-L/14 の補助関数のテスト（重みの読み込みは重いため行わない）．"""
import os
import sys
from types import SimpleNamespace

import numpy as np

EX031_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex031_alphaclip_large")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX031_DIR)

import model as E31_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX031_DIR)


def test_region_features_empty_has_model_dim():
    """箱が無い画像は，モデルの出力の次元（ViT-L/14 は768）の空の特徴を返す．"""
    fake = SimpleNamespace(base=SimpleNamespace(model=SimpleNamespace(visual=SimpleNamespace(output_dim=768))))
    f = E31_MODEL.region_features(fake, None, np.zeros((0, 4)))
    assert tuple(f.shape) == (0, 768)


def test_weight_path_is_l14():
    """重みは ViT-L/14（GRIT-1M + MaskImageNet）の公式のファイル名．"""
    assert os.path.basename(E31_MODEL.ALPHA_CLIP_L14_WEIGHT) == "clip_l14_grit+mim_fultune_6xe.pth"
