"""
ex045：80種類の名前と細かい名前の整合を取る（order_087）．学習は行わない．

箱の80種類の名前 c（式5）の確からしさ m_coco が κ 以上で，式4 の細かい名前が c の枝（c とその下位のノード）の外にある場合，
c の枝の中で式4（枝の合計が τ 以上のノードのうち，深さ＋合計が最大のもの．無ければ c）を選び直す．
箱ごとの量には，選び直した場合の名前（"alt_*"）を記録しておき，κ ごとの切り替えは apply_consistency で後から行う．
"""
import numpy as np

KAPPAS = [0.2, 0.3, 0.5, 0.7, 0.9]


def in_branch(parent, node, root):
    """
    ノードが root の枝（root 自身かその下位）にあるか．

    Args:
        parent (dict[str, str]): ノード → 親（根は "root"）．
        node (str | None): ノード．
        root (str): 枝の根のノード．

    Returns:
        bool: 枝にあれば True（node が None なら False）．
    """
    while node is not None and node != "root":
        if node == root:
            return True
        node = parent.get(node)
    return False


def branch_positions(children, pos, root):
    """
    root の枝の全てのノードの列の番号．

    Args:
        children (dict[str, list[str]]): ノード → 子．
        pos (dict[str, int]): ノード → 列の番号．
        root (str): 枝の根．

    Returns:
        np.ndarray: 列の番号．
    """
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        if n in pos:
            out.append(pos[n])
        stack += children.get(n, [])
    return np.array(out, int)


def restricted_choice(mass_row, positions, depth, tau, fallback):
    """
    枝の中での式4（枝の合計が τ 以上で深さ＋合計が最大の列．無ければ fallback）．

    Args:
        mass_row (np.ndarray): 1つの箱の枝の合計（N）．
        positions (np.ndarray): 枝のノードの列の番号．
        depth (np.ndarray): ノードの深さ（N）．
        tau (float): τ．
        fallback (int): 該当が無いときの列（枝の根）．

    Returns:
        int: 選んだ列の番号．
    """
    m = mass_row[positions]
    key = np.where(m >= tau, depth[positions] + m, -np.inf)
    return int(positions[int(np.argmax(key))]) if np.isfinite(key).any() else fallback


def apply_consistency(records, kappa):
    """
    m_coco が κ 以上で整合しない箱の細かい名前を，記録した選び直しの名前に替える．

    Args:
        records (list[dict]): 箱ごとの量（"coco_mass"，"alt_needed"，"alt_out_sub"，"alt_fine_mass"，"alt_coco_name" を持つ）．
        kappa (float): κ（np.inf なら替えない）．

    Returns:
        tuple[list[dict], int]: 替えた箱ごとの量，替えた箱の数．
    """
    out, n = [], 0
    for r in records:
        sw = np.asarray(r["alt_needed"], bool) & (np.asarray(r["coco_mass"]) >= kappa)
        n += int(sw.sum())
        if not sw.any():
            out.append(r)
            continue
        q = dict(r)
        q["out_sub"] = [a if s else o for o, a, s in zip(r["out_sub"], r["alt_out_sub"], sw)]
        q["fine_mass"] = np.where(sw, r["alt_fine_mass"], r["fine_mass"]).astype(np.float32)
        q["coco_name"] = np.where(sw, r["alt_coco_name"], r["coco_name"])
        out.append(q)
    return out, n
