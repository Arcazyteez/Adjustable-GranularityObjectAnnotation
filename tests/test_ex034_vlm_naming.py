"""ex034（order_069）の視覚言語モデルの入力の作り方と，答えの文字列の Synset への対応付けのテスト（モデルは読み込まない）．"""
import os
import sys

from PIL import Image

EX034_DIR = os.path.join(os.path.dirname(__file__), "..", "programs", "ex034_vlm_naming")
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.insert(0, EX034_DIR)

import model as E34_MODEL  # noqa: E402

# 他の実験のテストも data，model，train という同名のモジュールを読み込むため，読み込み後に取り除く
for _name in ("data", "model", "train"):
    sys.modules.pop(_name, None)
sys.path.remove(EX034_DIR)


def test_normalize_and_to_synset():
    """冠詞と記号を除き，句全体，最後の語の順に対応付け，辞書にある語義を優先する．"""
    assert E34_MODEL.normalize("A Guitar.") == ["guitar"]
    assert E34_MODEL.to_synset("Guitar", frozenset()) == "guitar.n.01"
    assert E34_MODEL.to_synset("traffic light", frozenset()) == "traffic_light.n.01"
    assert E34_MODEL.to_synset("red guitar", frozenset()) == "guitar.n.01"
    assert E34_MODEL.to_synset("bike", frozenset({"bicycle.n.01"})) == "bicycle.n.01"
    assert E34_MODEL.to_synset("", frozenset()) is None and E34_MODEL.to_synset("xqzv", frozenset()) is None


def test_make_input_crop_and_bbox():
    """crop は余白つきで切り抜いて短い辺を拡大し，bbox は写真全体と座標つきの質問を返す．"""
    image = Image.new("RGB", (1000, 500))
    img, q = E34_MODEL.make_input(image, [100, 100, 150, 120], "crop")
    assert min(img.size) >= E34_MODEL.MIN_SIDE and q == E34_MODEL.QUESTIONS["crop"]
    img, q = E34_MODEL.make_input(image, [100, 100, 150, 120], "bbox")
    assert max(img.size) <= E34_MODEL.MAX_SIDE and "bounding box [" in q
