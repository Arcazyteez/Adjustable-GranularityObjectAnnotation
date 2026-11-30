"""
ex031：Alpha-CLIP ViT-L/14（order_066）．学習は行わない．

ex019 の AlphaCLIPEmbedder（ViT-B/16）と同じ方法で，open_clip の OpenAI CLIP ViT-L/14（QuickGELU，224×224）のパッチ埋め込みに
αチャネル用の畳み込みを加え，公式の重み clip_l14_grit+mim_fultune_6xe.pth（GRIT-1M + MaskImageNet で学習．ViT-B/16 と同じ学習データ）を読み込む．
重みは公式の Google Drive から取得し，torch.load(weights_only=True) で読み込む（OpenXLab はこの環境から名前解決できなかった）．
文章エンコーダは元の CLIP ViT-L/14 のもの（Alpha-CLIP の学習でも固定されている）．
"""
import os

import numpy as np
import torch

from data import load_module

E19_DATA, E19_MODEL, _ = load_module("ex019")
ALPHA_CLIP_L14_WEIGHT = os.path.join(E19_DATA.DATASET_DIR, "weights", "clip_l14_grit+mim_fultune_6xe.pth")
NAME = "AlphaCLIP-ViT-L14_crop"


class AlphaCLIPL14(E19_MODEL.AlphaCLIPEmbedder):
    """Alpha-CLIP ViT-L/14．画像の特徴・文章の特徴・スコアの計算は ex019 の AlphaCLIPEmbedder と同じ．"""

    def __init__(self, name="AlphaCLIP-ViT-L14", weight=ALPHA_CLIP_L14_WEIGHT, device=E19_MODEL.DEVICE, batch_size=64):
        """
        Args:
            name (str): 表示名．
            weight (str): Alpha-CLIP の画像エンコーダの重みのパス．
            device (str): 推論デバイス．
            batch_size (int): 特徴計算のバッチサイズ．
        """
        self.base = E19_MODEL.clip_embedder(name, "ViT-L-14-quickgelu")
        visual = self.base.model.visual
        visual.conv1 = E19_MODEL.AlphaPatchEmbed(visual.conv1, visual.conv1.out_channels, visual.conv1.kernel_size[0])
        state = torch.load(weight, map_location="cpu", weights_only=True)
        mapped = {}
        for k, v in state.items():
            k = k.replace("attn.in_proj.weight", "attn.in_proj_weight").replace("attn.in_proj.bias", "attn.in_proj_bias")
            k = {"conv1.weight": "conv1.conv1.weight", "conv1_alpha.weight": "conv1.conv1_alpha.weight"}.get(k, k)
            mapped[k] = v
        visual.load_state_dict(mapped, strict=True)
        self.base.model = self.base.model.eval().to(device)
        self.name = name
        self.device = device
        self.batch_size = batch_size
        self.mean = torch.tensor(E19_MODEL.CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(E19_MODEL.CLIP_STD, device=device).view(1, 3, 1, 1)


def region_features(embedder, image, boxes, mode="crop"):
    """
    箱の領域の特徴（ex019 の region_features の Alpha-CLIP の場合と同じ入力の作り方）．

    Args:
        embedder (AlphaCLIPL14): 埋め込みモデル．
        image (PIL.Image.Image): 画像．
        boxes (np.ndarray): xyxy 形式の箱（K×4）．
        mode (str): Alpha-CLIP の入力（"crop" など）．

    Returns:
        torch.Tensor: L2 正規化した特徴（K×D）．
    """
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return torch.zeros(0, embedder.base.model.visual.output_dim)
    inputs = [E19_DATA.make_alpha_input(image, b, mode) for b in boxes]
    return embedder.image_features([x[0] for x in inputs], [x[1] for x in inputs])
