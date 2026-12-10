# L4・T4 の速度と CCU 調査

2026-12-07 15:18–15:22 UTC に Colab アカウントの利用状況を確認。GPU の eligible 一覧には L4、T4、A100、G4 が含まれたが、実際の作成要求は L4 standard、T4 standard、T4 highmem すべて `FAILED_PRECONDITION`。原因は提供側の返答だけから特定できない。各失敗後、ランタイム一覧が空であることを確認。GPU の速度、今回の CCU/hour、モデル互換性の実測値はない。実験前後残高 267.92156976581623 CCU、割り当て0、課金速度0。

既存記録では高メモリ CPU 0.26 CCU/hour、L4 standard 2.33 CCU/hour（2026-11-27 に観測、今回未再測定）。既存 Qwen4 CPU 実験の36回答通算生成速度8.1 tokens/s。第三者の BasinKV プロジェクトは同モデル UD-Q4_K_M・L4 24GB で独自の sparse KV、CPU MoE offload、長文脈条件で43.6 tokens/sと記載。https://github.com/zellige-ai/basinkv （自身の計測ではなく、モデル revision、プロンプト、runtime、コンテキスト、hardware設定の厳密な一致は未確認）。

仮に両値が持続し設定に占有時間全てを使えれば、CPU 8.1*3600/0.26=約112,154出力トークン/CCU、L4 43.6*3600/2.33=約67,365出力トークン/CCU。公平な直接比較ではなく、prefill・モデルロード・待機・転送を除く。L4 が CPU 8.1 tokens/s・0.26 CCU/h とこの単純計算で並ぶには約72.6 tokens/sが必要。実際の L4 速度と課金を同一ワークロードで測り、TTFT、prefill、出力品質、立ち上げ時間込みで検証する必要がある。

他者の T4 standard 16GB + 12GB RAM の事例（https://teapawt.net/xiaomovps?filter=posts）は約1.32 CCU/hour、UD-IQ2_XXS で33–38 tok/s と報告。低量子化と Engram SSD lazy loading を使い、Q4 と重みおよび品質が異なるため、前述のCPU結果と同等モデルの比較ではない。利用者アカウントの同時点価格でもない。T4 33–38 tok/sを採用できるかには品質と再現性の実測が不可欠。介入研究ではQ4と量子化の違いも交絡する。
