# Round-5B B1/B2 実測結果 — B1 負の結果 + B2 採用

**日付:** 2026-07-08 / **担当:** B1 (round5b-fastscan) / **機:** AMD Threadripper 3990X (AVX2, no AVX512)

**結論（先出し）:**
- **B1（4-bit fast-scan フィルタ + 正確 re-check）は負の結果。** カーネルは正しく動作し recall
  ビット一致だが、seeding scan +13〜36% / scan_tier −19% QPS で **net 損**。本機の 2 適用点は
  port5-compute-bound ではなく load-latency-bound で、port5 削減（4-bit LUT）が効かず 2-pass
  （フィルタ scan + survivor 再score）が純増するため。WS-1（seeding-ET 負の結果）と同族。
- **B2（presort undershoot 修正）は採用。** sift np48 低 recall 帯で **recall +0.0035 @ QPS −1.5%**、
  glove np128（大 cap）は **0% 回帰**（405→405 QPS, recall 不変）。
- **成果物:** B1 の q4 カーネル + RED テストは **SDE 検証済み reference として温存**（B3 Phase 3 の
  Extended RaBitQ が uint8 飽和加算カーネルに乗るため、doc §4.1）。seeding/scan_tier 統合と env
  トグルは **revert**（デッドパスなし）。B2 は既定化（トグルなし）。

---

## 1. B1 カーネル（温存）

`include/arcflare/RoutingPQ.hpp`:
- `RoutingPQLUT::planes_q4` + `gpq4_derive_q4(lut, shift)`: 8-bit LUT を `>> shift` で b-bit 化
  （4/5/6-bit = shift 4/3/2）。floor 量子化 ⟹ `(2^shift)·acc_qb ≤ acc8`（単調下界）。
- `gpq4_scan_block_q4_et_{avx2,avx512}`（1-block, ET）/ `gpq4_scan_q4_{avx2,avx512}_4block`
  （4-block, 固定閾値 seeding 用）: **vpshufb → vpaddusb(uint8 飽和加算)**、byte→word widening
  全廃、`GPQ4_ET_CHUNK` ごとに uint16 昇格 + reset（`q_chunk = min(8, 255/max_qb)` で任意 M 安全）。
- **superset フィルタ**: `thr = eps_q16 >> shift`、keep `acc_qb ≤ thr`。8-bit survivor は必ず含む
  （証明 doc-comment）。survivor のみ既存 8-bit 経路で exact 再score → 最終選抜ビット一致。

**RED→GREEN**（`tests/test_routing_pq_kernel.cpp`）: mask == scalar {acc_qb≤thr}（thr/cnt 掃引）、
**superset 不変**（{acc8≤eps_q16}⊆{acc_qb≤thr}）、4-block==1-block、**AVX2≡AVX512BW ビット一致**。
shift∈{4,3,2}×M∈{16,18,32,64,128}。**AVX2 native + SDE(`sde64 -icl`, icelake-server) ALL PASS。**

## 2. B1 統合の実測（revert 済み、健全モード・inline 引数・共有 lock）

### ① beam seeding single-global emit（AF_PROFILE, seed scan µs）
| dataset | scan µs base→q4 | seed µs | recall base/q4 |
|---|---|---|---|
| glove np128 | 899 → 1224 (**+36%**) | 1729→2128 (+23%) | 0.9814 = 0.9814 |
| sift np64   | 1585 → 2146 (**+35%**) | 2544→3204 (+26%) | 0.9993 = 0.9993 |
| nytimes np64| 827 → 932 (**+13%**) | 1874→2032 (+8%) | 0.9300 = 0.9300 (tombstone safe) |

### ② scan_tier scan_partition（glove sr=300 np=100, QPS, 交互×2）
- base 1778/1737 (~1758) → q4 1433/1406 (~1420) = **−19% QPS**、recall 0.9355 ビット一致。

**recall は全点ビット一致**（安全網も機能）だが両適用点で net 損。5/6-bit variant も同傾向
（survivor は減るが scan は baseline 超えず）。

### 根本原因
- seeding scan は **load-latency bound**: 148k member の packed 4-bit code を DRAM/L3 から読む。
  float カーネルの compute（widening 含む）は load latency 下に隠れており、port5 を減らしても
  wall-clock は縮まない。q4 は「全 block を q4 scan + survivor block を 8-bit 再score」の 2-pass で
  load/compute が純増。baseline の branch-free SIMD emit（`gpq4_batch_ip_4block`+`af_emit16`）が
  既に最速。
- scan_tier は i16 partial-sum ET（Round-4 K1）が既に far-block を早期棄却しており、q4 は survivor
  block を i16 で**2 度読み**する分が純増。partition は小さく compute-bound だが再score が上回る。
- WS-2 の port5 分析は「カーネル単体の compute throughput」の理論値であり、大規模 member 集合上の
  実 scan が memory-latency-bound である点を捉えていなかった。**カーネル理論 ≠ 適用点の実効ボトルネック。**

## 3. B2 undershoot 修正（採用）

`src/Index.cpp` single-global presort: legacy は 2048-point strided sample で cap-quantile 閾値を
overshoot 1.3x 推定 → compaction → survivor に exact nth_element。**小 cap（低 recall 帯）では sample
rank `srank` が極小（数点の順序統計）で分位推定が低バイアス → survivor w < cap → seed 取りこぼし**
（WS-1: sift np48 0.7749 vs exact 0.7792）。

**修正:** 1.3x-srank が `B2_SMALL_SRANK=32` 未満（= 小 cap の undershoot-prone 帯）のときのみ
overshoot を 2.0x に上げる。大 cap（srank≫32）は 1.3x のまま**バイト一致で不変** → 回帰ゼロ。

| config | recall base→B2 | QPS base→B2 | 判定 |
|---|---|---|---|
| sift np48 ef=48 psm=4（undershoot 帯） | 0.9924 → **0.9965** (+0.0041) / 0.9924→0.9959 (+0.0035, 交互平均) | 838→825 (**−1.5%**) | **採用**（+0.003↑ & −2% 以内）|
| glove np128 psm=22（大 cap） | 0.9814 → 0.9814 | 405 → 405 | **0% 回帰** |

`w~1.3×cap`（sift np48）ゆえ nth_element は µs オーダー（初回計測の topk +185µs は CPU 競合ノイズ、
`w=240` を計装確認）。**採用・既定化（env トグルなし）。**

### 80T チャンピオン回帰チェック（既定化シップ前、main=d2d5858 vs B2、交互×3、共有 lock）
B2 は per-query ロジックゆえ thread 数非依存。band 帯（active）と非 band 帯（inactive）の 2 点で確認:

| config | 帯 | recall main→B2 | QPS main→B2 (80T, ±25% thermal) | 判定 |
|---|---|---|---|---|
| sift ef=48 psm=4 | band（active） | 0.9924 → **0.9965** (+0.0035) | ~5926 → ~5947（中立） | 回帰なし・recall 改善 |
| glove np128 psm=22 | 非 band（inactive） | 0.9814 → 0.9814 | 順序依存: main先=4156/mine先=4223（**先行側が勝つ thermal 効果**、逆順で反転を実測） | 回帰なし（byte 一致経路）|

非 band 点は overshoot=1.3x のまま legacy とバイト一致実行（recall 完全一致で裏付け）。QPS 差は 80T の
先行実行 thermal edge であり、順序反転で mine が勝つことを実測（4223 vs 4195）→ **B2 起因の回帰なし**。
**結論: 80T champion 回帰なし。**

## 4. 計測整合性の教訓（誤診 2 件の顛末）

**根本原因は計測ハーネスのシェルバグ。** 複数語のシェル変数（`A="10 128 300 ..."; bench ... $A`）が
bench 引数へ**展開されず `argc<=4`** となり、**全パラメータが既定値**（n_probe=16, presort_seed_mult=0
→ single-global 無効）で走っていた。`search()` 入口の計装で確定。これが 2 つの誤診を生んだ:
1. **「rebuildRoutingPQ の bimodal 非決定性」**: 「0.9181@5465（退化）」は退化コードブックではなく
   既定パラメータの別動作点、「0.9814@400（健全）」は inline 引数。retrain は決定的で bimodal は無い。
2. **「共有 index の書換衝突」**: mtime 19:57:06 は元 build 時刻で、退化数値を index 変化と誤帰属したもの。

**プロトコル追記（必須）:** bench 引数は **inline 展開**（複数語変数の非展開に注意）+ **計装で
params を確認**してから A/B を確定すること。健全性は config 行の `n_probe`/`psm` と、必要なら
`search()` 計装で verify。

## 5. Disposition
- **B1**: 負の結果。q4 カーネル + RED テスト温存（reference, 統合なし）。seeding/scan_tier 統合・env
  トグルは revert 済。
- **B2**: 採用・既定化。
- 全 unit PASS（AVX2: routing_pq_kernel / beam_searcher / index、SDE icelake: routing_pq_kernel）。
