# SetIndex: 1-bit MinHash routing は exact beam に支配される (負の結果)

Date: 2026-11-03 / 対象: `include/arcflare/SetIndex.hpp` (CONTEXT.md D4)

## 結論

kosarak-jaccard / movielens10m-jaccard の両方で、`sig_bits > 0` (256 / 512-bit の 1-bit MinHash を
ノード内に連続格納した routing) は、同一 recall での QPS が exact beam (`sig_bits=0`) より **低い**。
signature routing は、ef を 512 まで上げても exact beam の recall に届かない (kosarak: 256-bit で
0.678、512-bit で 0.842。exact は ef=16 で 0.810)。実装計画 (scratchpad の t-jaccard-plan.md C3) の A/B ゲート
(同一 recall で QPS が上がらなければ既定 OFF) に従い、**routing は既定 OFF (`sig_bits=0`) のまま**にする。
なお sig 行と exact 行は別 build の比較であり、CONTEXT.md 不変条件の「同一 index の A/B」ではない。
recall 差 (例: ef=64 で 0.39 vs 0.95) がグラフの build 間ばらつき (0.001〜0.005) より桁違いに大きいため結論は変わらない。
コードは opt-in として残す (impact-A、既存経路への影響なし)。

## 測定条件

- ホスト: ローカル開発機 (AVX2 のみ、`-march=native`、kernel=avx2 をベンチが出力)。published 値とは別 ISA。
- ベンチ: `tests/bench_set_index.cpp`。測定スレッドを core 0 に pin。`taskset -c 0-31`。
- contended 行は `--contend=30` (pin 済みの背景 30 スレッドが同じクエリを実行、`cmd/sub_bench.hpp` と同方式)。
- `flock -x /tmp/dig5_bench.lock` 内で、開始前に cores 0-31 の busy コア数 <= 4 を確認 (全て 0)。
- recall_annb = 距離閾値 recall (結果距離 <= k 番目の GT 距離 + 1e-3、**加算**。`metrics.py` knn_threshold)。k=10。
- index: n=74962 (kosarak) / 69363 (ml10m)、R=48, nn_k=64, alpha=1.2, landmark=64, seed=42。
  NN-descent は multi-thread なので build ごとにグラフは僅かに異なる (同一 index での A/B ではない点に注意。
  下の sig 行は sig=0 とは別 build)。
- 各点: 500 クエリを >= 2〜4 秒繰り返した QPS。recall は 1 周目。1 点 1 回測定 (median ではない)。

## 結果 (kosarak, solo, rerank=0 = pool 全体を exact rerank)

| 構成 | ef | recall_annb | QPS | p50 us |
|---|---|---|---|---|
| exact beam | 16 | 0.8100 | 13560 | 63.9 |
| exact beam | 64 | 0.9484 | 5314 | 170.3 |
| exact beam | 256 | 0.9878 | 1812 | 498.4 |
| sig256 | 64 | 0.3940 | 12724 | 77.9 |
| sig256 | 512 | 0.6778 | 1437 | 715.9 |
| sig512 | 64 | 0.5738 | 11134 | 89.1 |
| sig512 | 512 | 0.8416 | 1330 | 768.4 |

contended (1T + 30): exact ef=16/64/256 = 0.8100@13029 / 0.9484@5080 / 0.9878@1737、sig512 ef=512 = 0.8416@1175、
sig256 ef=512 = 0.6778@1264 (solo の約 0.9〜0.96 倍。working set が小さいので影響は小さい)。

`rerank=32` (pool の上位 32 のみ exact) は recall が頭打ち (sig256 0.30、sig512 0.48) で更に悪い。

movielens10m (solo): exact ef=16/64/256 = 0.8756@6800 / 0.9682@3134 / 0.9944@1254、sig512 ef=128/512 = 0.7602@5255 / 0.8888@1346。

## 原因 (最初の 2 点は理論値と測定で確認。後の 2 点は未計測の推定)

- 1-bit MinHash の J の推定標準誤差は sqrt((1-J^2)/bits)。256-bit で約 0.06。kosarak の top-100 GT の J は
  約 0.17〜0.27 (距離 0.73〜0.83) で、その幅は推定誤差と同程度。署名だけの順位付けでは真の近傍を取り分けられない。
- 単体テストの合成データに近い分布での参考値として、署名のみの brute-force 順位付けの top-128 recall は 0.71 (256-bit) / 0.90 (512-bit) (開発時の手元計測。テストとしては固定していない)。
- 集合の平均長が 56 (kosarak) と短く、exact 距離 (AVX2 8x8 merge) が既に十分安く、署名で削れる演算は小さいと推定 (kernel の ns/pair は未計測)。
- 署名の query 側計算 (256 hash x 平均 56 要素) もクエリ時間に加算されるはず (未計測)。

## 今後 (やるなら)

署名を routing の主役にするには推定誤差を J の幅より十分小さくする必要があり (bits >> 512)、その場合
1 近傍あたりの署名 (bits/8 B) が exact の set 本体 (kosarak 平均 224 B) に近づく (損益分岐は約 1792 bit)。
なお現行でも R=48・256-bit の neighbor block は 1536 B/ノードで、set 本体の約 7 倍を既に占める。やる価値は低い。
