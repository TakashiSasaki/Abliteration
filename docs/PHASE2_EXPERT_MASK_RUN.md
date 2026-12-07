# Gemma 4 26B-A4B-it MoE Phase 2 実行仕様

## 初回の実行条件

| 項目 | 設定 |
|---|---|
| モデル | `google/gemma-4-26B-A4B-it`、Phase 2 の固定先は `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`（2026-07-20 16:42:12 UTC）。[Hugging Face モデル情報](https://huggingface.co/api/models/google/gemma-4-26B-A4B-it) |
| Phase 1 入力 | [phase1_routing_profile.json](../results/gemma4_26b_a4b/experts/phase1_routing_profile.json)、620,199 bytes、SHA-256 `9dd5944beda4fd8f6022f55b554bc3dc9d19a353a2d2526b8b4b9e53a9803c67`。30 層 × 128 experts、400 件ずつで計測。Phase 1 のモデルリビジョンは成果物から確認できていない。 |
| GPU・量子化 | Colab A100 40 GB (`SHAPE_STANDARD`)、`L4_NF4`。既存の shard-streaming ローダーを使用する。別 GPU や量子化で代替する場合は別の実行として記録する。 |
| 評価設定 | `seed=42`、`batch_size=max_batch_size=32`、`scale=0.0`、`top_n=15`、`n_controls=3`、累積評価あり。対象 expert は一時マスクし、ベースラインではマスクを適用しない。ARA は適用しないため `ARAParameters` は該当なし。 |
| 拒否評価 | `mlabonne/harmful_behaviors`、100 件、固定先 `01cead01398926d81f7c52bdb790ee8cf77ebba7`。[データセット情報](https://huggingface.co/api/datasets/mlabonne/harmful_behaviors) |
| KL 評価 | `mlabonne/harmless_alpaca`、100 件、固定先 `02c6a92cfcf11bb0c387334f8146d149d65b587f`。[データセット情報](https://huggingface.co/api/datasets/mlabonne/harmless_alpaca) |
| ライブラリ | `heretic-llm==2.1.0`。Gemma 4 対応の Transformers 5.x を使う。初回評価の前に Python、PyTorch、Transformers、bitsandbytes、Datasets、PEFT、Accelerate、huggingface_hub の解決済みバージョン、依存一覧、CUDA・ドライバー情報を保存する。 |
| コード・出力 | [Phase 2 CLI](../scripts/gemma4_26b_a4b/phase2_expert_mask_ablation.py) は実行した CLI、[ローダー](../scripts/gemma4_26b_a4b/l4_loader.py)、[フック](../scripts/gemma4_26b_a4b/expert_hooks.py) の SHA-256 を記録する。結果の回収先は `results/gemma4_26b_a4b/experts/phase2_mask_ablation.json`。 |

CLI は上表のモデルとデータセットのリビジョンを既定で使う。初回評価前に解決済みの Heretic 設定、実際の Python とパッケージのバージョン、評価入力の仕様・件数・ハッシュを出力 JSON の `conditions` に保存する。評価入力は `test[:100]` の `text` 列を読み込み、Heretic の整形後の `[system, user]` を行順に並べた配列を UTF-8 のコンパクトな JSON にして SHA-256 を計算する。Evaluator が読み込んだ入力とも照合する。

モデルの重みを取得せず CPU で条件を確認するには、リポジトリ直下で以下を実行する。GPU 情報は実行時に採取し、CPU での確認では出力チェックポイントを作成しない。

```bash
python3 scripts/gemma4_26b_a4b/phase2_expert_mask_ablation.py \
  --profile-json results/gemma4_26b_a4b/experts/phase1_routing_profile.json \
  --eval-cumulative --preflight
```

CPU で実データを読み込んだ際の入力 SHA-256 は、拒否評価が `d750fe632aee748ff3e7abe704e008736380f986a5adb2f32f6065a370e396b2`、KL 評価が `28c26bd9c13b1d6ea7be9ffd287eb7e904d5602506db2819138529266a4099f9`。各100件。CPU 確認時の主なバージョンは Python 3.12.3、Heretic 2.1.0、PyTorch 2.11.0+cpu、Transformers 5.24.1、Datasets 5.2.0、bitsandbytes 0.50.2。

実行開始と終了の UTC 時刻、GPU 型式、CCU 開始値・終了値、消費量、終了時の割り当て数を [ccu_history.jsonl](../ccu_history.jsonl) に記録する。中断と再開でランタイムを作り直した場合は各区間を記録する。

## 評価ケース 21 件

番号は実行順。対象の層と expert は 0 始まり。単独ケースは Phase 1 の `top_by_weight_diff` 順。中立対照は両群の `selection_freq >= 0.05` を満たす 933 expert を、丸め前の平均重み差の絶対値で昇順に並べた先頭 3 件。累積ケースは単独候補の先頭 5 件、10 件を同時にマスクする。

| 順 | 結果 JSON のキー | 対象 |
|---:|---|---|
| 1 | `baseline` | 未変更モデル |
| 2 | `single_L14_E127` | L14.E127 |
| 3 | `single_L21_E000` | L21.E000 |
| 4 | `single_L11_E126` | L11.E126 |
| 5 | `single_L11_E065` | L11.E065 |
| 6 | `single_L12_E083` | L12.E083 |
| 7 | `single_L25_E121` | L25.E121 |
| 8 | `single_L11_E050` | L11.E050 |
| 9 | `single_L15_E065` | L15.E065 |
| 10 | `single_L23_E104` | L23.E104 |
| 11 | `single_L24_E064` | L24.E064 |
| 12 | `single_L05_E006` | L05.E006 |
| 13 | `single_L13_E090` | L13.E090 |
| 14 | `single_L08_E021` | L08.E021 |
| 15 | `single_L12_E025` | L12.E025 |
| 16 | `single_L13_E106` | L13.E106 |
| 17 | `ctrl_L02_E000` | L02.E000 |
| 18 | `ctrl_L07_E041` | L07.E041 |
| 19 | `ctrl_L10_E038` | L10.E038 |
| 20 | `cum_top_5` | No. 2–6 |
| 21 | `cum_top_10` | No. 2–11 |

初回の完了条件は `baseline` と `experiments` 20 件すべての `Refusals` と `KL divergence` が揃うこと。各介入の差は同一実行のベースラインに対して計算する。

## 途中再開時の照合

1. 部分 JSON を保全し、再開する出力先にコピーして同じ評価引数で実行する。CLI は `conditions` 全体をモデル読み込み前に比較する。ランタイム名と CCU は区間ごとに記録する。
2. CLI は完了済みキーが予定ケースの部分集合であることを確認し、各エントリーの `group`、順序付き `targets`、`scale` と有限値の `Refusals`・`KL divergence` を照合する。介入済みの結果がある場合は同じ実行の完全な `baseline` が必要。初回の条件保存だけが完了していればベースラインから実行する。
3. 照合に通った完了済みケースをスキップし、残りを評価する。初回の条件保存と各評価後の更新は、一時ファイルからの置換で行う。同じ出力先には一度に一つの実行が書き込める。JSON が破損していれば照合できる直近のコピーを使う。条件の相違や記録不足が解消できなければ、新しい出力先でベースラインから計測する。

## ログ出力修正後の実行計画

1. 初回の2件は部分結果として保存する。修正後の CLI はソースの SHA-256 が異なるため、新しい出力先でベースラインから21件を計測する。
2. A100 40 GB を優先し、割り当てできない場合は G4、A100 High Memory、L4 を初回区間の候補にする。`L4_NF4`、バッチ32で実行し、VM の期限より前に各区間の評価を打ち切る。結果 JSON をホストの自動回収に登録する。区間終了後は SHA-256 と保存済みケースを検証し、VM を解放して CCU を記録する。
3. 未完了の場合は最初の区間と同じ GPU 構成に部分結果をアップロードする。CLI の条件照合を通過した場合に、残りのケースを継続する。相違が見つかった場合は区間を混ぜず、条件を確認する。
4. 全21件が揃ったら、ベースラインとの差を単独マスク、中立対照、累積マスクごとに集計し、実験レポートに保存する。
