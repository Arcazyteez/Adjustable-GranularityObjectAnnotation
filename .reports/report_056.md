# report_056：ex022 の比較画像と同じ画像の，正解（GT）だけの画像を追加

## 1. 実施内容
ex022（YOLO11x と DETR の検出の比較）の比較画像 `fig_examples_detr_gain.png`，`fig_examples_yolo_gain.png` と同じ画像について，COCO の正解の箱だけをクラス名つきで描いた画像を作り，同じフォルダに保存した．新しい推論は行っていない．既存の出力（表と比較画像）の値は変わっていない．

- **変更：** `programs/ex022_yolo_detr_region_check/train.py` に `gt_counts()`（正解の数とクラスの内訳）と `draw_gt_examples()`（正解だけの画像）を加えた．
- **出力（`outputs/ex022_yolo_detr_region_check/`）：**
  - `fig_examples_detr_gain_gt.png`：`fig_examples_detr_gain.png` と同じ6枚
  - `fig_examples_yolo_gain_gt.png`：`fig_examples_yolo_gain.png` と同じ6枚
  - `table_examples_gt.csv`：12枚の正解の数（全体，人物，人物以外）とクラスの内訳

各画像の見出しは「GT: 全体，person: 人物，other: 人物以外」の数である．正解の箱は緑で，左上にクラス名を書いた．

## 2. 結果
### 2.1 比較画像の12枚の正解の数

| 比較画像 | 画像ID | 正解 | 人物 | 人物以外 | 主なクラス |
| :--- | ---: | ---: | ---: | ---: | :--- |
| detr_gain | 529568 | 35 | 0 | 35 | wine glass×10，cup×8，bowl×7 |
| detr_gain | 474021 | 25 | 4 | 21 | book×13，person×4，remote×4 |
| detr_gain | 215778 | 19 | 0 | 19 | book×13，cup×2，keyboard×2 |
| detr_gain | 163117 | 27 | 12 | 15 | kite×12，person×12 |
| detr_gain | 222559 | 25 | 11 | 14 | boat×12，person×11 |
| detr_gain | 163057 | 22 | 13 | 9 | person×13，kite×5，car×4 |
| yolo_gain | 266981 | 28 | 13 | 15 | person×13，car×12 |
| yolo_gain | 397681 | 28 | 1 | 27 | carrot×13，orange×10 |
| yolo_gain | 260470 | 22 | 6 | 16 | cake×13，person×6 |
| yolo_gain | 271116 | 35 | 13 | 22 | person×13，wine glass×7，tie×5 |
| yolo_gain | 481390 | 34 | 13 | 21 | person×13，chair×13，tie×6 |
| yolo_gain | 40471 | 20 | 0 | 20 | bottle×4，cup×3，spoon×3，knife×3 |

![DETR だけが検出した正解が多い6枚の正解](ex022_detr_gain_gt.png)

![YOLO11x だけが検出した正解が多い6枚の正解](ex022_yolo_gain_gt.png)

### 2.2 test 全体の正解の数
test の500枚の正解は合計3458個（人物1090個，人物以外2368個）で，1枚あたり平均6.9個である．中央値は4個（25〜75%点は2〜10個），最大は35個であり，20個以上の画像は32枚（6.4%）である．

## 3. 考察
- 比較画像の12枚は，正解が19〜35個と多い画像である．比較画像は「片方の検出器だけが見つけた正解が多い画像」を選んでおり，正解が多い画像ほど選ばれやすい．そのため，test の典型的な画像（中央値4個）よりも混み合った画像である．
- 多くの画像で，本や凧，ボート，にんじんなど，同じクラスの小さな物が多数注釈されている．YOLO11x と DETR の差は，こうした小さく密集した物を囲めるかどうかで生じている．

## 4. 未解決の論点
- 比較画像は混み合った画像に偏っている．典型的な画像での比較が必要であれば，正解の数が中央値に近い画像からも例を選ぶ．
- COCO の注釈には付け漏れがある（例：棚の本の一部だけが注釈されている）．「正解に当たらない箱」の一部は，実際には物を囲んでいる可能性がある．
