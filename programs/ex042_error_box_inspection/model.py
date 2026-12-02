"""
ex042：自動の評価で誤りとされた箱の群分けと抽出（order_082）．学習は行わない．

- A：COCO の名前の箱で「背景」（ex041 の classify_box：どの正解とも合わない）．
- B：80種類以外の名前の箱で，COCO と LVIS の80種類以外のどの正解とも IoU ≥ 0.5 で重ならない箱（確かめられない箱）．
- C：80種類以外の名前の箱で，LVIS の80種類以外の物体と IoU ≥ 0.5 で重なるが，名前が合わない箱（ex037 の non_wrongname）．
目で見た判定の種類は JUDGEMENTS（Claude が画像を見て付ける）．
"""
import numpy as np

GROUPS = {"A": 40, "B": 30, "C": 30}  # 群ごとに抽出する箱の数
JUDGEMENTS = {
    "real_error": "本当の誤り（その名前の物は写っていない，または全く違う物）",
    "unannotated": "注釈が無いだけ（名前の物が写っていて，箱も合っている）",
    "near_name": "名前はほぼ正しい（近い語，上位の語，同じ物の別の言い方）",
    "part_or_loc": "物体の一部・位置のずれ（名前の物はあるが，箱が合わない）",
    "unclear": "判断できない（小さすぎる，ぼやけているなど）",
}


def noncoco_group(iou_non, iou_coco, name_ok):
    """
    80種類以外の名前の箱1つの群．

    Args:
        iou_non (np.ndarray): LVIS の80種類以外の正解との IoU（G_n）．
        iou_coco (np.ndarray): COCO の正解との IoU（G_c）．
        name_ok (np.ndarray): LVIS の80種類以外の正解ごとに名前が合うか（G_n，bool）．

    Returns:
        str: "B"，"C"，または目で見る対象外の "T"（名前も正しく当たる），"O"（COCO の物体に当たる）．
    """
    hit = np.asarray(iou_non) >= 0.5
    if (hit & np.asarray(name_ok, bool)).any():
        return "T"
    if hit.any():
        return "C"
    if (np.asarray(iou_coco) >= 0.5).any():
        return "O"
    return "B"


def sample(table, seed=0):
    """
    群ごとに決まった数の箱を無作為に選ぶ．

    Args:
        table (pd.DataFrame): 箱ごとの表（"group" の列を持つ）．
        seed (int): 乱数の種．

    Returns:
        pd.DataFrame: 選んだ箱（群の順，群の中は抽出の順）．
    """
    out = []
    for g, n in GROUPS.items():
        d = table[table.group == g]
        out.append(d.sample(n=min(n, len(d)), random_state=seed))
    return __import__("pandas").concat(out).reset_index(drop=True)
