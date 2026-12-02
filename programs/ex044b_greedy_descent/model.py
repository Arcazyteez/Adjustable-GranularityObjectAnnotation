"""
ex044b：式4 を確率の最も大きい枝をたどる形（greedy）に変える（order_086）．学習は行わない．

今の式4（ex030 の name_with_frame_rule，deepest）は，枝の合計が τ 以上のノードのうち最も深いもの（同じ深さなら合計が大きい
もの）を選ぶ．そのため，別の枝の深い語（banana に対する素材の枠の banana peel など）の合計が τ を少しでも超えると選ばれる．
greedy では，根から枝の合計が最も大きい子だけをたどり，その子の合計が τ 未満になったら止まる．止まったノードが枠の名前なら，
今と同じく rule で扱う（"abstain" なら答えなし）．
"""
import numpy as np


def greedy_path(children, pos, mass_row, tau):
    """
    1つの箱について，根から枝の合計が最も大きい子をたどる．

    Args:
        children (dict[str, list[str]]): ノード → 子のノード（根は "root"）．
        pos (dict[str, int]): ノード → mass の列の番号．
        mass_row (np.ndarray): 1つの箱の枝の合計（N）．
        tau (float): τ．

    Returns:
        str | None: 止まったノード（根の子がどれも τ 未満なら None）．
    """
    node = "root"
    while True:
        kids = [c for c in children.get(node, []) if c in pos]
        if not kids:
            break
        best = max(kids, key=lambda c: mass_row[pos[c]])
        if mass_row[pos[best]] < tau:
            break
        node = best
    return None if node == "root" else node


def greedy_name(namer, mass, tau, rule, generic):
    """
    greedy の式4（ex030 の name_with_frame_rule と同じ入出力）．

    Args:
        namer: TreeNamer（children，nodes を持つ）．
        mass (np.ndarray): 枝の合計（K×N）．
        tau (float): τ．
        rule (str): 枠の名前の扱い（"abstain"，"none"，"descend"）．
        generic (set[str]): 枠の名前のノード（ex030 の generic_nodes）．

    Returns:
        tuple[list[str | None], np.ndarray]: 出力のノード（K．答えなしは None），その枝の合計（K）．
    """
    pos = {n: j for j, n in enumerate(namer.nodes)}
    out, m = [], np.zeros(len(mass), np.float32)
    for b in range(len(mass)):
        node = greedy_path(namer.children, pos, mass[b], tau)
        if node is None or (node in generic and rule == "abstain"):
            out.append(None)
            continue
        if node in generic and rule == "descend":
            kids = [c for c in namer.children.get(node, []) if c in pos]
            if kids:
                node = max(kids, key=lambda c: mass[b, pos[c]])
        out.append(node)
        m[b] = mass[b, pos[node]]
    return out, m
