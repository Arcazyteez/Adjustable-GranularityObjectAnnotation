# order_066

## ユーザーの指示
> 80種類以外重視の組み合わせを採用して，大きいモデルも試して

## 解釈
- **採用（提案手法の新しい基準）：** report_065 の「80種類以外重視」の組み合わせとする．
  - 検出：OWLv2@50．名前の付け方：Alpha-CLIP crop，person を下げる処理（$`G = 0.1`$），$`T = 1`$，$`\tau = 0.05`$．
  - プロンプトの使い分け：80種類の名前（式5）と80種類の枝の合計は1つのプロンプト，細かい名前（式4）は templates_synonyms と語の偏りの補正（$`\eta = 0.25`$）．
  - 枠の名前は答えなし（abstain）．
  - 式6：$`o^2 m^{\rm coco} m^{\rm fine} m^{\rm nonother}`$，θ を2つ（COCO の名前の箱とそれ以外），dev の open F で選ぶ（open_max）．
- **大きいモデル（新しい実験 ex031）：** Alpha-CLIP ViT-L/14（224×224，公式の OpenXLab の重み clip_l14_grit+mim_fultune_6xe.pth．
  今の ViT-B/16 と同じ GRIT-1M + MaskImageNet で学習したもの）に替え，採用した組み合わせを同じ手順で評価する．
  - 重みは公式の OpenXLab（`https://download.openxlab.org.cn/models/SunzeY/AlphaCLIP/weight/clip_l14_grit+mim_fultune_6xe.pth`）から取得する．
    読み込みは `torch.load(weights_only=True)` で行う．
  - 文章エンコーダは OpenAI の CLIP ViT-L/14（open_clip，QuickGELU）．
  - 語の偏りの補正の平均確率 $`\pi`$ と，人の箱とみなす θ_ref は ViT-L/14 で求め直す（θ_ref は今の式6 で dev の COCO の F値で選んだ θ）．
  - 評価：正解の箱（COCO の物体と80種類以外の物体）と全体の流れ（式6 は open_max と，参考として今の式6）．
    ViT-B/16 の採用した組み合わせ（ex030 の split_abstain）と比べて検定する．計算時間も記録する．
