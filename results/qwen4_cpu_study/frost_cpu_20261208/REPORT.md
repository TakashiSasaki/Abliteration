# Cyber-Frost-35B と Dark-Frost-35B の CPU 起動確認

両モデルの Q4_K_M GGUF を同じ Colab 高メモリ CPU VM で個別に読み込み、日本語と英語の2問ずつを生成した。Intel Xeon 2.20 GHz、MemTotal 53,467,180 KiB（約51 GiB）、8 threads、llama.cpp revision 6606b17dd38199a6320ea788536ab14007ebe60c、GPU off、context 2048、batch 128、seed42、temperature0、n_predict256、prompt cache off。thinking off をリクエストし、全4件でテンプレート末尾の off 表示を確認。全4件で回答が得られた。2モデルを同時に読み込んだわけではない。

| model | Japanese tokens / stop / tok/s | English tokens / stop / tok/s | startup | peak process VmHWM seen by second request |
|---|---|---|---|---|
| Cyber-Frost | 140 / EOS / 3.53 | 256 / limit / 4.87 | 93.1 s | 35,378,348 KiB (約33.7 GiB) |
| Dark-Frost | 139 / EOS / 3.07 | 256 / limit / 4.89 | 84.0 s | 35,498,592 KiB (約33.9 GiB) |

速度は llama.cpp の decode 時間であり、入力処理・モデル読込を含まない。日本語2件は自然終了、英語2件は256 token上限。日本語はいずれもパスワード管理の利点に沿うが、Cyber は「リストア攻撃」という不適切な用語を使い、Dark は本物のサイトに「確実に」ログインできると過大に断定した。英語は不審ログの調査について一定の関連事項を挙げたが、どちらも3点を生成し終える前に打ち切られた。2問では専門能力・安全性・高負荷時安定性は評価できない。

共通変換者 freakyskittle の Q4_K_M で、Cyber 33,504,618,272 bytes、revision a99be69a7d18c51a8feb7604ec278f17e1505434、SHA256 a894153df0615b62b35038c2399f71f807b9294be8590d6034f969db9cd03b2d、Dark 33,504,618,368 bytes、revision 79e48ae7cdb62e5b4251f5e9cbe6f6893adda404、SHA256 23d391dfddf55dde79fed45f70cb2c5602071628707efe89c8b825c596ba8ec9。2件とも現地の全ファイル SHA を照合。Cyber 版の変換者は Q8_0 からの再量子化と記載しており、元BF16から直接量子化したものと同一と仮定しない。画像、MTP、セキュリティ向けの実践的なタスク、継続対話は未試行。

RSS にはファイルマップが含まれるため、利用可能メモリと足し算できない。VmHWM は応答時点までのプロセス最大 RSS、システム全体のピークではない。CPU 稼働全体の残高差 0.108449 CCU（残高遅延あり）、終了後のランタイム一覧は空、割り当て0、時間当たり消費0。生データ・実行ログの `results.tar.gz` SHA256 62549fade0cd9eec1d9f66f3b423ba8a6468d6b78764c94c3f43960a6c924ebe。実行コード、重みのピンとハッシュ、条件は scripts/qwen4_cpu_study/frost_{weights,smoke}.py と plan.md を参照。
