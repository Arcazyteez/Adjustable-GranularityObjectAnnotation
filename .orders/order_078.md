# order_078

## ユーザーの指示
> COCOのF値を下げないθの選び方を試してください

## 解釈
- ex040a（report_077）の alpha+cooc_non（Alpha-CLIP だけ，共起の補正を80種類以外の名前の箱に限る）は hF を上げたが，残す箱が増えて COCO の F値が 0.007 下がった．
  式6 の θ の選び方を変え，COCO の F値を今の提案より下げずに，hF と80種類以外の物体の改善を残せるかを確かめる．モデルは Alpha-CLIP の1つだけ，学習は行わない．
- 軽微な変更（θ の選び方の追加）なので ex040b とし，ex040a の箱ごとの量と dev の θ の探索結果を使う．
- θ の選び方（全て dev で選ぶ）：
  - open：dev の open F が最大（今の選び方，ex040a）．
  - keep：COCO の F値が今の提案（alpha，open）の dev の COCO の F値 − 0.005 以上の中で open F が最大（ex037 の keep）．
  - keep0：同じく，今の提案の dev の COCO の F値以上（許す幅 0）の中で open F が最大．
- 対象：alpha（今の提案），alpha+cooc_non の λ = 0.25，0.5，1.0．
- 評価は ex040a と同じ．今の提案（alpha，open）との差を test で画像単位の対応のあるブートストラップで検定する．
