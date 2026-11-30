"""
ex036：80種類以外の物体の箱の選別の改善（order_071）．学習は行わない．

- VLMScorer：ex034 の VLMNamer（Qwen2.5-VL-3B，bbox 入力）に，次の2つの量を加える．
  - answer_with_prob：名前の答えと，生成した語の確率の幾何平均（答えの確からしさ c）．
  - yes_prob：YES_QUESTION（箱の中が1つの物か）に yes と答える確率 y（最初の語の yes と no の確率から求める）．
- dedup_groups：重複の除去のグループ．
  - coco_label：今の方法（Alpha-CLIP の COCO のラベル，式5）．
  - alpha_fine：細かい名前が COCO のクラスでない箱は，Alpha-CLIP の細かい名前でグループを作る．
  - vlm：視覚言語モデルの名前が COCO のクラスでない箱は，その名前でグループを作る．
  COCO の名前の箱は，どれも今の方法と同じく COCO のラベルでグループを作る．
- judge_score：式6 の物らしさ．base（adopted：o²·m_coco·m_fine·m_nonother，owl：o²）に y^a と c^b を掛け，
  gate なら視覚言語モデルの答えが物の意味でない箱（PREFERRED_ROOTS の下位語でない）を 0 にする．
"""
import numpy as np
import torch

from data import load_module

E29_MODEL = load_module("ex029")[1]
E34_MODEL = load_module("ex034")[1]
E35_MODEL = load_module("ex035")[1]
ADOPTED_EXPONENTS = (2, 1, 1, 1)
YES_QUESTION = ("Does the region with bounding box [{x0}, {y0}, {x1}, {y1}] tightly contain one whole, distinct object? "
                "Answer yes or no.")
NONCOCO_PREFIX = "non:"


class VLMScorer(E34_MODEL.VLMNamer):
    """視覚言語モデルの名前の答えと確からしさ，箱の中が1つの物かの yes の確率を求める．"""

    def __init__(self, **kwargs):
        """
        Args:
            **kwargs: VLMNamer の引数．
        """
        super().__init__(**kwargs)
        tok = self.processor.tokenizer
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", " Yes", " yes")})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no", " No", " no")})

    def _inputs(self, images, questions):
        """
        チャットの形式にした入力．

        Args:
            images (list[PIL.Image.Image]): 画像．
            questions (list[str]): 質問．

        Returns:
            transformers.BatchFeature: モデルの入力．
        """
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}] for q in questions]
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        return self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)

    @torch.no_grad()
    def answer_with_prob(self, images, questions):
        """
        名前の答えと，生成した語（終わりの記号を含む）の確率の幾何平均．

        Args:
            images (list[PIL.Image.Image]): 画像（長さN）．
            questions (list[str]): 質問（長さN）．

        Returns:
            tuple[list[str], list[float]]: 答え（長さN），確からしさ（長さN）．
        """
        texts, probs = [], []
        eos = set(np.atleast_1d(self.model.generation_config.eos_token_id).tolist())
        for i in range(0, len(images), self.batch_size):
            inputs = self._inputs(images[i:i + self.batch_size], questions[i:i + self.batch_size])
            gen = self.model.generate(**inputs, max_new_tokens=E34_MODEL.MAX_NEW_TOKENS, do_sample=False,
                                      return_dict_in_generate=True, output_scores=True)
            seq = gen.sequences[:, inputs["input_ids"].shape[1]:]
            logp = torch.stack([torch.log_softmax(s.float(), -1) for s in gen.scores], 1)
            tok_lp = logp.gather(-1, seq.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            texts += [t.strip() for t in self.processor.batch_decode(seq, skip_special_tokens=True)]
            probs += [sequence_prob(tok_lp[b], seq[b].cpu().numpy(), eos) for b in range(len(seq))]
        return texts, probs

    @torch.no_grad()
    def yes_prob(self, images, questions):
        """
        yes/no の質問に yes と答える確率（最初の語の yes と no の確率の比）．

        Args:
            images (list[PIL.Image.Image]): 画像（長さN）．
            questions (list[str]): 質問（長さN）．

        Returns:
            list[float]: yes の確率（長さN）．
        """
        out = []
        for i in range(0, len(images), self.batch_size):
            inputs = self._inputs(images[i:i + self.batch_size], questions[i:i + self.batch_size])
            logits = self.model(**inputs).logits[:, -1].float()
            p = torch.softmax(logits, -1)
            yes, no = p[:, self.yes_ids].sum(-1), p[:, self.no_ids].sum(-1)
            out += (yes / (yes + no).clamp_min(1e-12)).cpu().tolist()
        return out


def sequence_prob(token_logp, tokens, eos):
    """
    生成した語の確率の幾何平均（最初の終わりの記号までを含み，その後の詰め物は除く）．

    Args:
        token_logp (np.ndarray): 各位置の生成した語の対数確率（T）．
        tokens (np.ndarray): 生成した語のID（T）．
        eos (set[int]): 終わりの記号のID．

    Returns:
        float: 確率の幾何平均．
    """
    n = len(tokens)
    for t, x in enumerate(tokens):
        if int(x) in eos:
            n = t + 1
            break
    return float(np.exp(np.mean(token_logp[:n]))) if n else 0.0


def yes_question(image, box):
    """
    yes/no の質問の入力画像と質問（座標は ex034 の bbox と同じ変換）．

    Args:
        image (PIL.Image.Image): 写真．
        box (list[float]): xyxy 形式の箱．

    Returns:
        tuple[PIL.Image.Image, str]: 入力画像と質問．
    """
    img, q = E34_MODEL.make_input(image, box, "bbox")
    coords = q[q.index("[") + 1:q.index("]")].split(", ")
    return img, YES_QUESTION.format(**dict(zip(("x0", "y0", "x1", "y1"), coords)))


def vlm_object(synset_name):
    """
    視覚言語モデルの答えの語義が物の意味か（ex035 の PREFERRED_ROOTS の下位語）．

    Args:
        synset_name (str | None): 答えの語義．

    Returns:
        bool: 物の意味なら True（対応付けられない答えは False）．
    """
    return synset_name is not None and E35_MODEL.is_object_sense(synset_name)


def dedup_groups(record, dedup):
    """
    重複の除去のグループ．

    Args:
        record (dict): 画像ごとの箱の量（"label"，"coco_name"，"alpha_sub"，"vlm_syn"，"vlm_coco"）．
        dedup (str): "coco_label"，"alpha_fine"，"vlm"．

    Returns:
        list[str]: グループの名前（長さK）．
    """
    labels = list(record["label"])
    if dedup == "coco_label":
        return labels
    if dedup == "alpha_fine":
        return [l if c else f"{NONCOCO_PREFIX}{s}" for l, c, (s, _) in zip(labels, record["alpha_coco"], record["alpha_sub"])]
    return [l if c else f"{NONCOCO_PREFIX}{s}" for l, c, s in zip(labels, record["vlm_coco"], record["vlm_syn"])]


def judge_score(record, base, y_exp, c_exp, gate):
    """
    式6 の物らしさ（重複の除去の前）．

    Args:
        record (dict): 画像ごとの箱の量（"det_scores"，"coco_mass"，"fine_mass"，"nonother"，"vlm_yes"，"vlm_conf"，"vlm_syn"）．
        base (str): "adopted"（o²·m_coco·m_fine·m_nonother）または "owl"（o²）．
        y_exp (float): yes の確率 y の指数．
        c_exp (float): 答えの確からしさ c の指数．
        gate (bool): 答えが物の意味でない箱を 0 にするか．

    Returns:
        np.ndarray: スコア（K，float64）．
    """
    exps = ADOPTED_EXPONENTS if base == "adopted" else (2, 0, 0, 0)
    s = E29_MODEL.combined_score(record, exps)
    if y_exp:
        s = s * np.power(np.clip(record["vlm_yes"], 0, 1), y_exp)
    if c_exp:
        s = s * np.power(np.clip(record["vlm_conf"], 0, 1), c_exp)
    if gate:
        s = s * np.array([vlm_object(x) for x in record["vlm_syn"]], np.float64)
    return s


def dedup_scores(record, score, dedup):
    """
    重複の除去で除く箱を −∞ にしたスコア．

    Args:
        record (dict): 画像ごとの箱の量．
        score (np.ndarray): judge_score の戻り値（K）．
        dedup (str): dedup_groups の dedup．

    Returns:
        np.ndarray: スコア（K）．
    """
    keep = E29_MODEL.E21_MODEL.dedup_mask(record["boxes"], dedup_groups(record, dedup), score, "nms_contain")
    return np.where(keep, score, -np.inf)
