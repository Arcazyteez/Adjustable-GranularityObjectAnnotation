"""ex035（order_070）の語義の候補，語義の文，τ による細かさの調整，マスクの入力のテスト（モデルは読み込まない）．"""
import os
import sys

import numpy as np
from PIL import Image

EX035_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex035_sam_vlm_granularity")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX035_DIR)

import model as E35_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX035_DIR)


def test_candidate_senses_prefer_physical():
    """地名（location の下位語）などの物でない語義を除く．"""
    cands = E35_MODEL.candidate_senses("jersey")
    assert "new_jersey.n.01" not in cands and "jersey.n.03" in cands
    assert E35_MODEL.is_physical("guitar.n.01") and not E35_MODEL.is_physical("new_jersey.n.01")
    assert E35_MODEL.candidate_senses("") == []


def test_sense_prompt():
    """語義の文は「語, a kind of 上位語」．"""
    assert E35_MODEL.sense_prompt("guitar.n.01") == "guitar, a kind of stringed instrument"


class Namer:
    """辞書の語が skateboarder と skater と person の3語の命名器．"""
    word_nodes = ["skateboarder.n.01", "skater.n.01", "person.n.01"]


def test_path_granularity():
    """τ = 0 で答えの語義そのもの，τ を上げると枝の合計が τ 以上の上位語に粗くなる．"""
    g = E35_MODEL.PathGranularity(Namer)
    p = np.array([0.05, 0.1, 0.3])
    assert g.choose("skateboarder.n.01", p, 0) == "skateboarder.n.01"
    assert g.choose("skateboarder.n.01", p, 0.1) == "skater.n.01"         # skater の枝：0.05 + 0.1 = 0.15
    assert g.choose("skateboarder.n.01", p, 0.3) == "person.n.01"         # person の枝：0.45
    assert g.choose("skateboarder.n.01", p, 0.9) is None
    assert g.choose(None, p, 0) is None


def test_make_input_mask():
    """bbox_mask はマスクの外を暗くし，crop_mask はマスクの外を灰色にする．"""
    image = Image.new("RGB", (200, 100), (200, 200, 200))
    mask = np.zeros((100, 200), bool)
    mask[20:40, 20:60] = True
    img, q = E35_MODEL.make_input_mask(image, [20, 20, 60, 40], mask, "bbox_mask")
    assert "bounding box" in q and np.asarray(img)[0, 0, 0] == int(200 * E35_MODEL.DIM)
    img, _ = E35_MODEL.make_input_mask(image, [20, 20, 60, 40], mask, "crop_mask")
    assert tuple(np.asarray(img)[0, 0]) == E35_MODEL.GRAY


def test_first_object_sense():
    """物の意味の語義のうち WordNet の順で最初のもの（jersey は服，人の語はよく使われる意味）．"""
    assert E35_MODEL.first_object_sense("jersey") == "jersey.n.03"
    assert E35_MODEL.first_object_sense("man") == "man.n.01"
    assert E35_MODEL.first_object_sense("person") == "person.n.01"
    assert E35_MODEL.first_object_sense("") is None
