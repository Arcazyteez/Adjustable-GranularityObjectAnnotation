"""
ex034：視覚言語モデル（Qwen2.5-VL-3B-Instruct）による箱の物の名前（order_069）．学習は行わない．

- make_input：箱の入力画像と質問を作る．
  crop：箱の各辺に MARGIN の余白をつけて切り抜き，短い辺が MIN_SIDE 未満なら拡大する．質問は QUESTIONS["crop"]．
  bbox：写真全体の長い辺を MAX_SIDE 以下に縮め，モデルが内部で使う画像の大きさ（smart_resize）での箱の座標を質問に書く（Qwen2.5-VL は
  画像の座標で場所を指定できる）．初めは写真全体に赤い枠を描く方法（boxed）を試したが，枠を太くしても枠の中ではなく写真の目立つ物
  （luggage など）を答えたため，座標で指定する方法に替えた．
- VLMNamer：画像と質問（QUESTIONS）から，貪欲法で短い答え（最大 MAX_NEW_TOKENS トークン）を生成する．
  画像は 64〜256 個の 28×28 のパッチになるよう縮め，4枚ずつまとめて生成する（16枚・512パッチでは GPU のメモリ 12GB からあふれて
  非常に遅くなったため）．
- to_synset：答えの文字列を WordNet の名詞の Synset に対応付ける．小文字にして冠詞と記号を除き，句全体（"_" でつなぐ），
  最後の語の順に探す．語義が複数ある場合は，VG の木の語彙（辞書）にある語義を優先し，無ければ第1語義とする（正解は使わない）．
"""
import re

import numpy as np
import torch
from nltk.corpus import wordnet as wn

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MARGIN = 0.1
MIN_SIDE = 224
MAX_SIDE = 640
MAX_NEW_TOKENS = 10
MIN_PIXELS, MAX_PIXELS = 64 * 28 * 28, 256 * 28 * 28
QUESTIONS = {"crop": "What object is shown in this image? Answer with a short noun phrase (one or two words) only.",
             "bbox": "What is the object in the region with bounding box [{x0}, {y0}, {x1}, {y1}]? "
                     "Answer with a short noun phrase (one or two words) only."}
ARTICLES = {"a", "an", "the", "some"}


def make_input(image, box, mode):
    """
    箱の入力画像と質問を作る．

    Args:
        image (PIL.Image.Image): 写真．
        box (list[float]): xyxy 形式の箱．
        mode (str): "crop" または "bbox"．

    Returns:
        tuple[PIL.Image.Image, str]: 入力画像と質問．
    """
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    x0, y0, x1, y1 = (float(v) for v in box)
    if mode == "crop":
        mx, my = MARGIN * (x1 - x0), MARGIN * (y1 - y0)
        img = image.crop((max(0, x0 - mx), max(0, y0 - my), min(image.width, x1 + mx), min(image.height, y1 + my)))
        short = min(img.size)
        if short < MIN_SIDE:
            r = MIN_SIDE / max(short, 1)
            img = img.resize((max(1, round(img.width * r)), max(1, round(img.height * r))))
        return img, QUESTIONS["crop"]
    s = min(1.0, MAX_SIDE / max(image.size))
    img = image.resize((round(image.width * s), round(image.height * s))) if s < 1 else image.copy()
    h, w = smart_resize(img.height, img.width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    sx, sy = w / img.width * s, h / img.height * s
    q = QUESTIONS["bbox"].format(x0=round(x0 * sx), y0=round(y0 * sy), x1=round(x1 * sx), y1=round(y1 * sy))
    return img, q


class VLMNamer:
    """Qwen2.5-VL-3B-Instruct で，画像の物の名前を短く答えさせる．"""

    def __init__(self, model_id=MODEL_ID, device="cuda", batch_size=4):
        """
        Args:
            model_id (str): Hugging Face のモデル名．
            device (str): 推論デバイス．
            batch_size (int): 一度に生成する画像の数．
        """
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16).eval().to(device)
        self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        self.processor.tokenizer.padding_side = "left"
        self.device = device
        self.batch_size = batch_size

    @torch.no_grad()
    def answer(self, images, questions):
        """
        画像ごとに質問の答えを生成する．

        Args:
            images (list[PIL.Image.Image]): 画像（長さN）．
            questions (list[str]): 質問（長さN）．

        Returns:
            list[str]: 答え（長さN）．
        """
        out = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i:i + self.batch_size]
            msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
                    for q in questions[i:i + self.batch_size]]
            texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            inputs = self.processor(text=texts, images=batch, padding=True, return_tensors="pt").to(self.device)
            gen = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            gen = gen[:, inputs["input_ids"].shape[1]:]
            out += [t.strip() for t in self.processor.batch_decode(gen, skip_special_tokens=True)]
        return out


def normalize(text):
    """
    答えの文字列を正規化する（小文字，記号を除く，最初の行だけ，先頭の冠詞を除く）．

    Args:
        text (str): 答え．

    Returns:
        list[str]: 語のリスト．
    """
    text = text.strip().split("\n")[0].lower()
    words = re.sub(r"[^a-z0-9\- ]", " ", text).split()
    while words and words[0] in ARTICLES:
        words = words[1:]
    return words


def to_synset(text, vocab):
    """
    答えの文字列を WordNet の名詞の Synset に対応付ける．

    Args:
        text (str): 答え．
        vocab (frozenset[str]): 優先する Synset 名の集合（VG の木の語彙）．

    Returns:
        str | None: Synset 名（対応付けられなければ None）．
    """
    words = normalize(text)
    if not words:
        return None
    for cand in ("_".join(words), words[-1]):
        senses = wn.synsets(cand, pos=wn.NOUN)
        if senses:
            names = [s.name() for s in senses]
            preferred = [n for n in names if n in vocab]
            return preferred[0] if preferred else names[0]
    return None
