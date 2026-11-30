"""
ex036 の実行の全体の進み具合を，tqdm の進み具合の棒でターミナルに表示する（train.log を数秒ごとに読む）．

全体の作業量は「dev の画像 500 枚 + test の画像 500 枚 + dev で探す式6 の条件 N_CONDITIONS 個」とする
（視覚言語モデルの1枚と，θ の探索の1条件は，どちらも約20秒で同じくらいの時間である）．
残り時間は，この表示を始めてからの速さで tqdm が見積もる．

使い方（プロジェクトのルートで）：
    .venv_pytorch/bin/python programs/ex036_noncoco_box_selection/progress.py
Ctrl+C で終わる（実行中の train.py には影響しない）．
"""
import os
import re
import time

from tqdm import tqdm

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", "ex036_noncoco_box_selection", "train.log")
FIG = os.path.join(os.path.dirname(LOG), "fig_loss.png")
N_IMAGES = {"dev": 500, "test": 500}
N_CONDITIONS = 4 + 92
INTERVAL = 5
TQDM = re.compile(r"(VLM dev|VLM test|段階A|段階B): +\d+%\|[^|]*\| *(\d+)/(\d+)")


def last_states(text):
    """
    ログの中の各段階の最後の進み具合．

    Args:
        text (str): ログの全文（\\r を改行にしたもの）．

    Returns:
        dict[str, tuple[int, int]]: 段階 → (済んだ数, その実行の全体の数)．
    """
    return {m.group(1): (int(m.group(2)), int(m.group(3))) for m in TQDM.finditer(text)}


def images_done(states, split, text):
    """
    分割の済んだ画像の数（途中から再開した実行では，tqdm の全体の数が残りの数になるため補う）．

    Args:
        states (dict): last_states の戻り値．
        split (str): "dev" または "test"．
        text (str): ログの全文．

    Returns:
        int: 済んだ画像の数．
    """
    if re.search(rf"VLM {split}: [0-9.]+ 秒/箱", text):
        return N_IMAGES[split]
    n, total = states.get(f"VLM {split}", (0, N_IMAGES[split]))
    return N_IMAGES[split] - total + n


def progress(text):
    """
    全体の済んだ量と，今の段階の名前．

    Args:
        text (str): ログの全文．

    Returns:
        tuple[int, str]: 済んだ量（画像の枚数 + 条件の数），段階の名前．
    """
    st = last_states(text)
    dev, test = images_done(st, "dev", text), images_done(st, "test", text)
    n_search = min(sum(st.get(k, (0, 0))[0] for k in ("段階A", "段階B")), N_CONDITIONS)
    if os.path.exists(FIG):
        return dev + test + N_CONDITIONS, "完了"
    if dev < N_IMAGES["dev"]:
        return dev, f"dev の視覚言語モデル {dev}/{N_IMAGES['dev']} 枚"
    if test < N_IMAGES["test"]:
        return dev + test, f"test の視覚言語モデル {test}/{N_IMAGES['test']} 枚"
    return dev + test + n_search, f"式6 の条件の探索 {n_search}/{N_CONDITIONS}"


def read_log():
    """
    ログを読む（\\r を改行にする）．

    Returns:
        str: ログの全文（無ければ空）．
    """
    if not os.path.exists(LOG):
        return ""
    with open(LOG, encoding="utf-8", errors="ignore") as f:
        return f.read().replace("\r", "\n")


def main():
    """数秒ごとにログを読み，全体の進み具合を tqdm で表示する．"""
    total = sum(N_IMAGES.values()) + N_CONDITIONS
    done, stage = progress(read_log())
    with tqdm(total=total, initial=done, desc="ex036 全体", unit="枚・条件", dynamic_ncols=True) as bar:
        while True:
            text = read_log()
            done, stage = progress(text)
            bar.update(done - bar.n)
            bar.set_postfix_str(stage)
            if "Traceback" in text:
                bar.write("エラーで止まりました（outputs/ex036_noncoco_box_selection/train.log を確認してください）")
                return
            if stage == "完了":
                return
            time.sleep(INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
