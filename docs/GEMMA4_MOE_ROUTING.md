# Gemma 4 26B-A4B-it のエキスパートとルーティング

## エキスパートの配置

テキストデコーダの全30層（0〜29）が MoE ブロックを持ち、各層に128個、モデル全体で3,840個のエキスパートがあります。番号は層内のインデックスなので、第11層の `L11.E065` と第15層の `L15.E065` は別々の重みを持ちます。Phase 1 の実測でも、全30層でトークンの振り分けを記録しました。[モデル構成](../HANDOFF_26B_EXPERTS.md#1-goal--4-phase-plan) · [Phase 1 ルーティング記録](../results/gemma4_26b_a4b/experts/phase1_routing_profile.json)

実験報告にある13、16、18、19、21、28層は、既存の層単位 ARA 実験で選んだ介入先です。エキスパートの配置範囲は全30層です。[層単位 ARA の探索結果](../EXPERIMENT_REPORT_26B_A4B.md#41-step-by-step-progression-summary)

## 層ごと、トークンごとの選択

各層のルーターは、自己アテンションと残差加算を終えた時点のトークンの内部表現を受け取ります。ルーターはトークンごとに、その層の128個をスコアリングし、上位8個の番号と重みを求めます。同じトークンでも、層が進むと内部表現が変わるので、選ばれる8個も変わり得ます。[ルーターの実装（Transformers v5.24.0）](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/gemma4/modeling_gemma4.py#L1165-L1195) · [ルーターの呼び出し](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/gemma4/modeling_gemma4.py#L1235-L1258)

選ばれたエキスパートの出力は、付与された重みで合成されます。Gemma 4 のデコーダ層は、その MoE 出力を同じ層の MLP 出力と合成して、層の出力となる内部表現を更新します。[エキスパート出力の合成](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/gemma4/modeling_gemma4.py#L1140-L1162) · [デコーダ層の出力](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/gemma4/modeling_gemma4.py#L1252-L1275)

## 上の層に渡る情報

エキスパートの番号と重みは、選択した層の MoE ブロック内で使います。次の層には、その処理結果を反映した内部表現が引き継がれます。エキスパートの番号や重みを受け渡す引数はありません。下の層でどのエキスパートが選ばれたかは、内部表現の変化を通じて、上の層の選択に間接的に影響し得ます。[デコーダ層間の受け渡し](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/gemma4/modeling_gemma4.py#L1503-L1530)

Phase 1 では各層の MoE ブロックにフックを登録し、選ばれた番号と重みを観測しました。保存済みの JSON は層・エキスパートごとの選択回数や重みの集計です。個々のトークンが全層でどのエキスパートを通ったかを調べるには、トークン単位の記録が必要です。[計測フック](../scripts/gemma4_26b_a4b/expert_hooks.py) · [Phase 1 ルーティング記録](../results/gemma4_26b_a4b/experts/phase1_routing_profile.json)
