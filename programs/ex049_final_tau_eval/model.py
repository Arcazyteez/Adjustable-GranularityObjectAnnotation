"""
ex049：既定の τ を 0.1 にした今の提案の最終の評価（order_092）．学習は行わない．

- 比べる2つの τ：今までの既定の 0.05 と，新しい既定の 0.1（ex047 で dev と test の hF が最大）．
- 表に出す指標と，その説明（まとめの文書でそのまま使う）．
"""
OLD_TAU, NEW_TAU = 0.05, 0.1
METRICS = {
    "f1": "COCO F（残した全ての箱を80種類で数える）",
    "coco80_f1": "COCO F80（80種類の名前の箱だけを数える）",
    "open_f1": "open F（80種類以外の物体も含めた F値）",
    "sub_hF": "hF（COCO の物体の細かい名前の階層的 F値）",
    "sub_hP": "hP（付けた名前のうち正しい部分の割合）",
    "sub_hR": "hR（正解の細かさのうち届いた割合）",
    "sub_naming_acc": "COCO の物体の細かい名前の正解率",
    "noncoco_recall": "80種類以外の物体を囲めた割合",
    "noncoco_name_acc": "80種類以外の物体の名前も正しい割合",
    "kept_per_image": "1枚あたりの残した箱の数",
}
PIPELINE = [   # 流れの図の段（題，説明，色）．学習する段は無い
    ("1. detect", "OWLv2\ntop 50 boxes / image\n(class-agnostic)", "#dbe9f6"),
    ("2. box -> word probs", "Alpha-CLIP ViT-B/16\nwords of the\nWordNet ∩ VG tree", "#dbe9f6"),
    ("3. corrections", "person suppression,\nfine-word debias (η),\nco-occurrence (λ, non-COCO)", "#fde9d9"),
    ("4. name (eq. 3-5)", "subtree mass on the tree\ndeepest node with\nmass ≥ τ (τ = 0.1)", "#e2f0d9"),
    ("5. keep box (eq. 6)", "o² m_coco m_fine m_nonother\n≥ θ (two θ, dev open F)", "#fff2cc"),
    ("output", "box + name\n(coarse ↔ fine by τ)", "#eeeeee"),
]
TESTED = ["coco_f1", "coco80_f1", "open_f1", "sub_hF"]   # 対応のあるブートストラップで検定する指標


def diff_rows(old, new, split):
    """
    2つの τ の指標の表（1つの分割）．

    Args:
        old (dict): τ = OLD_TAU の指標．
        new (dict): τ = NEW_TAU の指標．
        split (str): 分割．

    Returns:
        list[dict]: 指標ごとの "split"，"metric"，"old"，"new"，"diff"．
    """
    return [{"split": split, "metric": m, "old": float(old[m]), "new": float(new[m]), "diff": float(new[m] - old[m])}
            for m in METRICS if m in old and m in new]
