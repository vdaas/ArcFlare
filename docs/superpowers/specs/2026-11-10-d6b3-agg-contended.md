# D6/B3 `d6b3_agg` contended 劣化の調査 (Q1: 劣化は実在するか) — 2026-11-10

結論: **低 ef の contended 劣化 (2026-11-08: 0.973 / 0.960 / 0.954) は再現しなかった。Q1 の時点でノイズと判断し、brief の指示どおり Q2 / Q3 は実施していない。**
生データ・script・再計算は `2026-11-10-d6b3-agg-contended-raw/` (`sh docs/superpowers/specs/2026-11-10-d6b3-agg-contended-raw/recompute.sh` を repo root から実行、出力は `recompute-output.txt`)。
先行 spec: `2026-11-08-d6b3-agg-meas.md`。

## 1. 条件

- binary: HEAD 3dba7e5 + 本調査の bench-only commit (f103507) を `AF_SQ4=ON AF_SQ8=ON` Release で build (scratch、`-j2`)。index = sift-b1 コピー + `arcflare sq4u-build` (mt_sq4u.bin 64,000,556 byte)。
- 設計は 11-08 の contended と同一: `taskset -c 0-31` + `--contend=30` (測定 core 0)、flock `/tmp/dig5_bench.lock`、busy<=4、pair 内の順序は round ごとに交互、k=10、n_probe=1、beam_mode=sq4、`--hnsw-seed=1 --sq4u=1 --pf2hop=1` (T1)。AGG は `--d6b3-agg=1 --rerank-n=R --d6b3-pf=1`、(ef,R) は `frozen.json` (24/96, 40/48, 48/64, 128/96)。
- 全 run を jsonl に記録 (rc 含む)。落とした run は 0。rc=1 は recall<0.99 を意味するだけ (null: rc=1 が 60、rc=0 が 20、q1: rc=1 が 120、rc=0 が 40)。`no_result_block=0`、`beam_not_taken=0`、`agg_inert=0` (analyze.py の出力)。
- 推定: pair = 同一 (band, round) の 2 run、ratio = qps(腕)/qps(T1)。band ごとの median と median の 95% bootstrap CI (10000 resample、seed 20261110)。

## 2. bench-only 変更 (commit f103507, `cmd/sub_bench.hpp` のみ)

`--contend-bg-t1=1`: 背景 thread の params を T1 相当 (d6b3_agg off / rerank_n=0 / rerank_factor=0 / implicit_rerank on) にする。Q2 の「AGG が遅いのか、AGG の背景が負荷を増やすのか」の切り分け用。
flag 無し = 挙動不変: `AF_DUMP_IDS` cmp (base 3dba7e5 vs 新 binary、ef {24,64,256} × 5 flag 組 + contended の flag 有無) が `SUMMARY IDENTICAL=27 DIFFERENT=0 INVALID=0` (`cmpdump.result`。ids のみで距離は dump されない)。
**Q1 で測定を止めたため、この flag は測定には使っていない** (不要なら commit ごと落としてよい)。

## 3. 結果

### 3.1 A/A null (T1 vs T1、同一 binary、同一 design、10 pairs/band、`null.jsonl`)

| band (ef) | median T1b/T1a | 95% CI | min | max |
| --- | --- | --- | --- | --- |
| 24 | 0.9900 | [0.9817, 1.0184] | 0.979 | 1.075 |
| 40 | 1.0046 | [0.9944, 1.0222] | 0.956 | 1.031 |
| 48 | 0.9938 | [0.9700, 1.0009] | 0.930 | 1.038 |
| 128 | 1.0050 | [0.9979, 1.0163] | 0.983 | 1.040 |
| pooled (n=40) | 0.9999 | [0.9928, 1.0058] | 0.930 | 1.075 |

contended の per-band median の null 幅は概ね ±2〜3%。

### 3.2 T1 vs AGG (20 pairs/band、fresh、`q1.jsonl`)

| band (ef, R) | n | median AGG/T1 | 95% CI | min | max | recall_annb |
| --- | --- | --- | --- | --- | --- | --- |
| 24, R=96 | 20 | 0.9969 | [0.9878, 1.0041] | 0.973 | 1.035 | 0.9179 |
| 40, R=48 | 20 | 1.0012 | [0.9973, 1.0121] | 0.965 | 1.038 | 0.9640 |
| 48, R=64 | 20 | 1.0047 | [0.9977, 1.0134] | 0.972 | 1.039 | 0.9743 |
| 128, R=96 | 20 | 1.0653 | [1.0631, 1.0699] | 1.054 | 1.100 | 0.9969 |
| pooled (n=80) | 80 | 1.0074 | [1.0018, 1.0171] | | | |

recall_annb は各 band で T1 と AGG が同値 (null の T1 の値と一致)。

### 3.3 11-08 の contended データを同じ推定で再計算 (`2026-11-08-d6b3-agg-meas-raw/cont.jsonl`、10 pairs/band)

| band | median | 95% CI | min | max |
| --- | --- | --- | --- | --- |
| 24 | 0.9732 | [0.9536, 1.0115] | 0.936 | 1.379 |
| 40 | 0.9598 | [0.9477, 1.0061] | 0.854 | 1.020 |
| 48 | 0.9541 | [0.9118, 0.9895] | 0.803 | 1.046 |
| 128 | 1.0528 | [1.0489, 1.0766] | 1.004 | 1.088 |
| pooled (n=40) | 0.9815 | [0.9602, 1.0130] | | |

T1 の絶対 QPS (median、11-08 → 今回): 24: 21972 → 22110、40: 15543 → 15304、48: 13447 → 13174、128: 6096 → 6082。系の状態は同等だった。

## 4. 解釈

確立していること (上記の測定コマンドの出力に基づく):
- 20 pairs の fresh 測定で、ef 24/40/48 の AGG/T1 median は 0.997 / 1.001 / 1.005 で、CI は全て 1.0 を含む。劣化は再現しない。
- 11-08 の値を同じ推定で見ると、band 24 / 40 の CI も 1.0 を含む。band 48 だけ CI 上限 0.9895 で 1 を僅かに外れるが、min 0.803 / 0.854 の外れ値 pair が median と CI を引いている。null (min 0.930) より外れ値が大きい。
- ef 128 の AGG 利得は両データで +5.3% / +6.5% (CI は 1.0 を含まない) と一貫し、本測定では実在する。

仮説 (未検証): 11-08 の低 ef の 0.95〜0.97 は、個別 run の外れ値 (背景 load の乱れ等) による見かけの劣化。今回の測定はこれと整合するが、外れ値の原因そのものは調べていない。11-08 binary と今回の binary は別 build (ソース差は bench の追加分のみ、flag 無しの ids は同一) であり、build 差の寄与は切り分けていない。

## 5. 判断材料 (推奨のみ)

- contended の低 ef 劣化を理由に d6b3_agg を reject する根拠は、本測定では支持されない。
- ただし 11-08 の採用基準は solo (3/4 band で >=1.05 を要求) で FAIL (solo は +4.5〜4.8%)、この結論は本調査では変わらない。contended は低 ef で中立 (~1.00)、ef 128 で +6.5%。
- 11-08 の contended 規則 (pooled >= 1.03 かつ全 band >= 1.00) を今回の fresh データに機械的に当てると、pooled 1.0074 < 1.03、band 24 の median 0.9969 < 1.00 なので依然 FAIL。変わったのは「低 ef が有意に負」という解釈で、規則の合否ではない。
- 低 ef の contended を更に確かめるなら、別時刻・別 session で同設計を再実行する (今回 Q2 の分解は Q1 がノイズ判定だったため行っていない)。Q2 / Q3 (T0g / pf0 / R=16,32 / bg=T1、AF_PROFILE 版の phase 別計測) は未実施。

## 6. 逸脱

- Q2 / Q3 は brief の「Q1 がノイズなら止める」に従い未実施。
- 解析 script の初版が baseline を `T1*` の先頭一致で選んでおり、null で T1a / T1b の取り違え (n=5) を起こした。`T1` / `T1a` を明示する形に直して再計算し、本書の数値は修正後の `recompute-output.txt` のもの。
