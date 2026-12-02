"""
ex041：重複の除去の箱の選び方と，残した COCO の名前の箱の誤りの分類（order_081）．学習は行わない．

重複の組：同じ80種類の名前の箱を優先度の高い順に見て，先に残した箱（組の代表）と IoU ≥ NMS_IOU，または自分の面積の
CONTAIN_RATIO 以上が代表の箱に含まれる箱を，その代表の組に入れて除く（ex021 の dedup_mask と同じ判定）．
- score：優先度はスコア（今の方法）．代表の箱をそのまま残す．
- largest：score と同じ組で，代表の名前とスコアのまま箱の位置を組で一番大きい箱にする．
- union：同じく，組の全ての箱を囲む外側の箱にする．
- wbf：同じく，組の箱の座標をスコアの重みで平均する（Weighted Box Fusion）．
- score_area：優先度をスコア × 箱の面積^κ にする（代表は自分の名前とスコアのまま）．
"""
import numpy as np

NMS_IOU = 0.5
CONTAIN_RATIO = 0.8
BOX_RULES = ["score", "largest", "union", "wbf"]
KAPPAS = [0.25, 0.5, 1.0]
ERROR_TYPES = ["correct", "duplicate", "wrong_class", "noncoco_object", "part", "too_large", "misaligned", "background"]


def box_area(boxes):
    """
    箱の面積．

    Args:
        boxes (np.ndarray): xyxy 形式の箱（K×4）．

    Returns:
        np.ndarray: 面積（K）．
    """
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def overlap(a, b):
    """
    2つの箱の集合の IoU と，a の面積のうち b に含まれる割合．

    Args:
        a (np.ndarray): 箱（K×4）．
        b (np.ndarray): 箱（G×4）．

    Returns:
        tuple[np.ndarray, np.ndarray]: IoU（K×G），包含の割合（K×G）．
    """
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa, ab = box_area(a), box_area(b)
    union = aa[:, None] + ab[None, :] - inter
    return inter / np.maximum(union, 1e-9), inter / np.maximum(aa[:, None], 1e-9)


def dedup_clusters(boxes, groups, priority):
    """
    重複の組を作る（優先度の高い順に，同じグループで先に残した箱と重なる箱をその組に入れて除く）．

    Args:
        boxes (np.ndarray): 箱（K×4）．
        groups (list[str]): グループ（80種類の名前，K）．
        priority (np.ndarray): 優先度（K）．

    Returns:
        tuple[np.ndarray, np.ndarray]: 残すか（K，bool），組の代表の番号（K．代表は自分の番号）．
    """
    k = len(boxes)
    keep, leader = np.ones(k, bool), np.arange(k)
    if k < 2:
        return keep, leader
    iou, contain = overlap(boxes, boxes)
    groups = np.asarray(groups)
    kept = []
    for i in np.argsort(-np.asarray(priority, np.float64), kind="stable"):
        hit = [j for j in kept if groups[j] == groups[i] and (iou[i, j] >= NMS_IOU or contain[i, j] >= CONTAIN_RATIO)]
        if hit:
            keep[i], leader[i] = False, hit[0]
        else:
            kept.append(i)
    return keep, leader


def merged_box(boxes, weights, rule):
    """
    1つの組の代表の箱の位置．

    Args:
        boxes (np.ndarray): 組の箱（M×4．最初が代表）．
        weights (np.ndarray): スコア（M）．
        rule (str): BOX_RULES のいずれか．

    Returns:
        np.ndarray: 箱（4）．
    """
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    if rule == "largest":
        return boxes[int(np.argmax(box_area(boxes)))]
    if rule == "union":
        return np.concatenate([boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)])
    if rule == "wbf":
        w = np.clip(np.nan_to_num(np.asarray(weights, np.float64), neginf=0.0), 0, None)
        w = w if w.sum() > 0 else np.ones(len(boxes))
        return (boxes * w[:, None]).sum(axis=0) / w.sum()
    return boxes[0]


def dedup_boxes(boxes, groups, scores, rule, kappa=0.0):
    """
    重複を除き，残す箱の位置を決める．

    Args:
        boxes (np.ndarray): 箱（K×4）．
        groups (list[str]): グループ（K）．
        scores (np.ndarray): 式6 のスコア（K）．
        rule (str): BOX_RULES のいずれか，または "score_area"．
        kappa (float): score_area の κ．

    Returns:
        tuple[np.ndarray, np.ndarray]: 残すか（K，bool），箱（K×4．残す箱は決めた位置，除く箱は元の位置）．
    """
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    priority = scores * box_area(boxes) ** kappa if rule == "score_area" else scores
    keep, leader = dedup_clusters(boxes, groups, priority)
    out = boxes.copy()
    if rule in ("score", "score_area"):
        return keep, out
    for i in np.where(keep)[0]:
        members = [i] + [j for j in np.where(leader == i)[0] if j != i]
        out[i] = merged_box(boxes[members], np.asarray(scores)[members], rule)
    return keep, out


def classify_box(box, label, tp, gt_boxes, gt_labels, matched, noncoco_boxes):
    """
    残した COCO の名前の箱1つの誤りの種類．

    Args:
        box (np.ndarray): 箱（4）．
        label (str): 箱の80種類の名前．
        tp (bool): クラスを含めた照合で正解になったか．
        gt_boxes (np.ndarray): COCO の正解の箱（G×4）．
        gt_labels (list[str]): COCO の正解のクラス（G）．
        matched (set[int]): 正解の箱のうち，他の箱が正解として対応した番号．
        noncoco_boxes (np.ndarray): 80種類以外の物体（LVIS）の正解の箱（H×4）．

    Returns:
        str: ERROR_TYPES のいずれか．
    """
    if tp:
        return "correct"
    same = np.array([g == label for g in gt_labels], bool)
    iou, inside = overlap(box[None], gt_boxes) if len(gt_boxes) else (np.zeros((1, 0)), np.zeros((1, 0)))
    iou, inside = iou[0], inside[0]
    gt_inside = overlap(gt_boxes, box[None])[1][:, 0] if len(gt_boxes) else np.zeros(0)
    if any(iou[g] >= 0.5 and same[g] and g in matched for g in range(len(gt_labels))):
        return "duplicate"
    if any(iou[g] >= 0.5 and not same[g] for g in range(len(gt_labels))):
        return "wrong_class"
    if len(noncoco_boxes) and overlap(box[None], noncoco_boxes)[0].max() >= 0.5:
        return "noncoco_object"
    if any(same & (inside >= 0.8)):
        return "part"
    if any(same & (gt_inside >= 0.8)):
        return "too_large"
    if any(same & (iou >= 0.1)):
        return "misaligned"
    return "background"
