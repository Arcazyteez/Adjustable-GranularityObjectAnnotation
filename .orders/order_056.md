# order_056

## ユーザーの指示
> ex022で正しいGTだけの写真もそのフォルダに入れてほしい、GTはどれぐらいあるかを知りたい

## 解釈
ex022（YOLO11x と DETR の検出の比較）の比較画像 `fig_examples_detr_gain.png`，`fig_examples_yolo_gain.png` は，検出の箱と見逃した正解を重ねて描いており，正解（COCO の注釈，GT）がいくつあるかが分かりにくい．
- 同じ画像について，正解の箱だけ（クラス名つき）を描いた画像を `outputs/ex022_yolo_detr_region_check/` に保存する（`fig_examples_detr_gain_gt.png`，`fig_examples_yolo_gain_gt.png`）．各画像の見出しに正解の数（人物，人物以外）を書く．
- 画像ごとの正解の数とクラスの内訳を CSV（`table_examples_gt.csv`）に保存する．
- 新しい推論は行わない．既存の出力は変わらない．
