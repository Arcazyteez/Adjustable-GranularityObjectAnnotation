"""
ex035：SAM のマスク，物の意味を優先する語義の対応付け，τ による細かさの調整（order_070）．学習は行わない．

- SamMasker：facebook/sam-vit-base で，箱を手がかりに物のマスクと形の確信度（predicted IoU）を求める．
- make_input_mask：視覚言語モデルの入力．bbox_mask は写真全体のマスクの外を暗くし（DIM 倍）質問に箱の座標を書く．
  crop_mask は箱を余白つきで切り抜き，マスクの外を灰色にする．
- 語義の対応付け（物の意味を優先）：答えの語の名詞の語義のうち，物の意味（PREFERRED_ROOTS：人工物，生物，食べ物，体の部分，植物の部分，
  自然の物，物質の下位語）を候補にし，WordNet の順（よく使われる順）で最初の語義を選ぶ（first_object_sense）．
  候補が無ければ physical_entity の下位語で location でないもの，それも無ければ全ての語義の最初．
- SenseChooser（比較用）：上の候補のうち，箱の Alpha-CLIP の特徴と各語義の文（"{語}, a kind of {上位語}" に "a photo of a" をつけたもの）の
  類似度が最大の語義を選ぶ．person.n.02（体）や man.n.10（ゲームの駒）のようなまれな語義を選びやすく，first_object_sense より悪かった．
- PathGranularity：答えの語義とその上位語（深さ EVAL_MIN_DEPTH 以上と COCO の80クラス）の道筋の上で，Alpha-CLIP の枝の合計
  （その語か下位語である辞書の語の確率の合計）が τ 以上の語のうち，答えの語義に最も近い（上位語をたどる段数が最小の）語を選ぶ
  （τ = 0 なら答えの語義そのもの）．WordNet の根からの深さで比べると，organism（深さ5）が person（深さ3）の上位語なのに深いと
  扱われるため，答えの語義からの段数で比べる．
"""
import functools

import numpy as np
import torch
from nltk.corpus import wordnet as wn
from PIL import Image

from data import load_module

E20_DATA = load_module("ex020")[0]
E34_MODEL = load_module("ex034")[1]
SAM_ID = "facebook/sam-vit-base"
DIM = 0.4
GRAY = (124, 116, 104)
EVAL_MIN_DEPTH = 4
PHYSICAL = "physical_entity.n.01"
PREFERRED_ROOTS = frozenset({"artifact.n.01", "organism.n.01", "food.n.01", "food.n.02", "body_part.n.01", "plant_part.n.01",
                             "natural_object.n.01", "substance.n.07", "solid.n.01", "fluid.n.01"})
LOCATION = "location.n.01"


class SamMasker:
    """SAM（ViT-B）で，箱ごとの物のマスクと形の確信度を求める．"""

    def __init__(self, device="cuda", chunk=64):
        """
        Args:
            device (str): 推論デバイス．
            chunk (int): 一度に処理する箱の数．
        """
        from transformers import SamModel, SamProcessor
        self.model = SamModel.from_pretrained(SAM_ID).eval().to(device)
        self.processor = SamProcessor.from_pretrained(SAM_ID)
        self.device = device
        self.chunk = chunk

    @torch.no_grad()
    def masks(self, image, boxes, keep_masks=True):
        """
        1枚の写真の箱ごとのマスクと形の確信度．

        Args:
            image (PIL.Image.Image): 写真．
            boxes (np.ndarray): xyxy 形式の箱（K×4）．
            keep_masks (bool): マスクを返すかどうか（False なら確信度だけ）．

        Returns:
            tuple[list[np.ndarray] | None, np.ndarray]: マスク（H×W，bool，長さK），確信度（K）．
        """
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return ([] if keep_masks else None), np.zeros(0, np.float32)
        inputs = self.processor(image, return_tensors="pt").to(self.device)
        emb = self.model.get_image_embeddings(inputs["pixel_values"])
        masks, scores = [], []
        for i in range(0, len(boxes), self.chunk):
            b = self.processor(image, input_boxes=[boxes[i:i + self.chunk].tolist()], return_tensors="pt").to(self.device)
            out = self.model(image_embeddings=emb, input_boxes=b["input_boxes"], multimask_output=False)
            scores.append(out.iou_scores[0, :, 0].float().cpu().numpy())
            if keep_masks:
                m = self.processor.image_processor.post_process_masks(out.pred_masks.cpu(), b["original_sizes"].cpu(),
                                                                       b["reshaped_input_sizes"].cpu())[0]
                masks += [x[0].numpy().astype(bool) for x in m]
        return (masks if keep_masks else None), np.concatenate(scores)


def make_input_mask(image, box, mask, mode):
    """
    マスクを使った視覚言語モデルの入力画像と質問を作る．

    Args:
        image (PIL.Image.Image): 写真．
        box (list[float]): xyxy 形式の箱．
        mask (np.ndarray): 物のマスク（H×W，bool）．
        mode (str): "bbox_mask" または "crop_mask"．

    Returns:
        tuple[PIL.Image.Image, str]: 入力画像と質問．
    """
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    if mode == "bbox_mask":
        arr[~mask] *= DIM
        return E34_MODEL.make_input(Image.fromarray(arr.astype(np.uint8)), box, "bbox")
    arr[~mask] = GRAY
    return E34_MODEL.make_input(Image.fromarray(arr.astype(np.uint8)), box, "crop")


@functools.lru_cache(maxsize=None)
def is_physical(synset_name):
    """
    物の語義か（physical_entity の下位語で，location の下位語でない）．

    Args:
        synset_name (str): Synset 名．

    Returns:
        bool: 物の語義なら True．
    """
    anc = set(E20_DATA.hypernym_distances(synset_name))
    return PHYSICAL in anc and LOCATION not in anc


@functools.lru_cache(maxsize=None)
def is_object_sense(synset_name):
    """
    物の意味の語義か（PREFERRED_ROOTS のいずれかの下位語）．

    Args:
        synset_name (str): Synset 名．

    Returns:
        bool: 物の意味なら True．
    """
    return bool(set(E20_DATA.hypernym_distances(synset_name)) & PREFERRED_ROOTS)


def candidate_senses(text):
    """
    答えの文字列の名詞の語義の候補（句全体，最後の語の順．物の意味の語義があればそれだけ，無ければ physical_entity の語義）．

    Args:
        text (str): 答え．

    Returns:
        list[str]: Synset 名のリスト（WordNet の順）．
    """
    words = E34_MODEL.normalize(text)
    if not words:
        return []
    for cand in ("_".join(words), words[-1]):
        senses = [s.name() for s in wn.synsets(cand, pos=wn.NOUN)]
        if senses:
            obj = [s for s in senses if is_object_sense(s)]
            phys = [s for s in senses if is_physical(s)]
            return obj or phys or senses
    return []


def first_object_sense(text):
    """
    物の意味を優先した語義（候補のうち WordNet の順で最初）．

    Args:
        text (str): 答え．

    Returns:
        str | None: Synset 名．
    """
    cands = candidate_senses(text)
    return cands[0] if cands else None


def sense_prompt(synset_name):
    """
    語義の文（"{語}, a kind of {上位語}"）．

    Args:
        synset_name (str): Synset 名．

    Returns:
        str: 文．
    """
    s = wn.synset(synset_name)
    word = s.lemma_names()[0].replace("_", " ")
    hyper = s.hypernyms() or s.instance_hypernyms()
    return f"{word}, a kind of {hyper[0].lemma_names()[0].replace('_', ' ')}" if hyper else word


class SenseChooser:
    """答えの語義を，物の意味を優先し，箱の Alpha-CLIP の特徴との類似度で選ぶ．"""

    def __init__(self, embedder):
        """
        Args:
            embedder: ex019 の AlphaCLIPEmbedder（text_features を持つ）．
        """
        self.embedder = embedder
        self.cache = {}

    def text(self, synset_name):
        """
        語義の文の特徴（キャッシュする）．

        Args:
            synset_name (str): Synset 名．

        Returns:
            torch.Tensor: 特徴（D）．
        """
        if synset_name not in self.cache:
            self.cache[synset_name] = self.embedder.text_features([sense_prompt(synset_name)])[0].float()
        return self.cache[synset_name]

    def choose(self, text, feat):
        """
        答えの語義を選ぶ．

        Args:
            text (str): 答え．
            feat (torch.Tensor): 箱の Alpha-CLIP の特徴（D）．

        Returns:
            str | None: Synset 名．
        """
        cands = candidate_senses(text)
        if len(cands) <= 1:
            return cands[0] if cands else None
        sims = [float(feat.float() @ self.text(c)) for c in cands]
        return cands[int(np.argmax(sims))]


class PathGranularity:
    """答えの語義の道筋の上で，Alpha-CLIP の枝の合計が τ 以上の最も深い語を選ぶ．"""

    def __init__(self, namer):
        """
        Args:
            namer (TreeNamer): ex020 の命名器（word_nodes：辞書の語の Synset）．
        """
        self.index = {}
        for k, w in enumerate(namer.word_nodes):
            for a in E20_DATA.hypernym_distances(w):
                self.index.setdefault(a, []).append(k)
        self.index = {a: np.array(v) for a, v in self.index.items()}
        self.coco = set(E20_DATA.class_synsets().values())

    def path(self, synset_name):
        """
        答えの語義と，評価に使う上位語（深さ EVAL_MIN_DEPTH 以上と COCO の80クラス）．

        Args:
            synset_name (str): Synset 名．

        Returns:
            list[tuple[str, int]]: (Synset 名, 答えの語義から上位語をたどる段数) のリスト．
        """
        out = [(synset_name, 0)]
        for a, dist in E20_DATA.hypernym_distances(synset_name).items():
            if a == synset_name:
                continue
            if wn.synset(a).min_depth() >= EVAL_MIN_DEPTH or a in self.coco:
                out.append((a, dist))
        return out

    def choose(self, synset_name, p, tau):
        """
        τ で細かさを変えた出力．

        Args:
            synset_name (str | None): 答えの語義．
            p (np.ndarray): 細かい名前に使う Alpha-CLIP の語の確率（W）．
            tau (float): τ．

        Returns:
            str | None: 出力の Synset 名（τ 以上の語が無ければ None）．
        """
        if synset_name is None:
            return None
        best, key = None, None
        for a, dist in self.path(synset_name):
            idx = self.index.get(a)
            m = float(p[idx].sum()) if idx is not None else 0.0
            if m >= tau and (key is None or (-dist, m) > key):
                best, key = a, (-dist, m)
        return best
