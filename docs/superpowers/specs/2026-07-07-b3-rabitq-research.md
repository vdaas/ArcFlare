# B3 Research Report — RaBitQ / SymphonyQG / NGT-QG / Glass の ArcFlare 統合可能性評価

**日付:** 2026-07-07 / **担当:** B3 research agent / **種別:** read-only research（ArcFlare への書き込み・ビルド・ベンチは未実施）
**目的:** ann-benchmarks GloVe-100 / NYTimes 帯の公式リーダー（SymphonyQG / Glass / NGT-QG）と基盤 quantization（RaBitQ）を調査し、ArcFlare の負けセル（glove-100 mid 対 ScaNN 2.6-3.2x、glove-100 1T 対 NGT-QG 2x、sift 1T 0.995 帯 対 Glass 1.3x）への効果と統合工数を評価する。

**最重要の前提（調査で判明した事実）:**
ArcFlare は既に **RaBitQ 1-bit estimator を実装済み**（`AsymDist.hpp` の `RABITQ_SCALE=√(π/2)`）で、かつ **SymphonyQG 型「隣接に量子化コードを inline 配置」も実装済み**（`SoAGraph.hpp` の `rpq_blocks_` / `neighbor_codes_`）。したがって本評価は「ゼロからの新規統合」ではなく **既存実装と正統版の差分（delta）** の評価である。以下、各手法の事実 → ArcFlare への含意（=不足点）→ confidence の順で記す。

---

## 1. RaBitQ（量子化の数学）

### 事実（一次ソース: arXiv 2405.12497 SIGMOD'24 / 2409.09913 SIGMOD'25 / github.com/gaoj0017/RaBitQ, VectorDB-NTU/RaBitQ-Library）

- **ランダム回転:** 全 index で 1 つの random orthogonal `P`（Gaussian の QR 分解）を残差 `o_r = P(o−c)`（c=IVF centroid）と query 双方に適用。目的は JL 不変性による **worst-case bound → with-high-probability bound の変換**（データ分布非依存化）。直交性で内積/L2 が保存されるので回転空間で量子化しても距離が戻る。
- **1-bit sign 量子化:** `x̄_b[i] = 1{(P(o−c))[i] > 0}`。復元 unit codeword `ō = Px̄`（各成分 ±1/√D）= 正規化残差に最も近いスケール hypercube の頂点。コードは D bit（B=ceil(D/64)*64 に padding）。
- **Unbiased estimator（核心）:** `ō` と真の unit 残差 `o`、query unit 残差 `q` に対し
  `⟨o,q⟩ ≈ ⟨ō,q⟩ / x₀`、ここで **`x₀ = ⟨ō,o⟩` は per-vector に保存するスカラ（経験的に D=10²〜10⁶ で ≈0.8 でほぼ一定）**。ランダム回転下で直交成分の期待値が 0 になるため **unbiased**。L2 距離へは
  `‖o_r−q_r‖² ≈ ‖o_r−c‖² + ‖q_r−c‖² − 2·‖o_r−c‖·‖q_r−c‖·(⟨ō,q⟩/x₀)`。
  実コードでは query 残差を 4-bit uniform SQ（`B_QUERY=4`）し、`⟨ō,q⟩` を bit×int の内積に落とす。`Factor{sqr_x, error, factor_ppc, factor_ip}`（load 時に導出）で scan は数 FMA になる。
- **Error bound:** `P{|⟨ō,q⟩/x₀ − ⟨o,q⟩| > √((1−x₀²)/x₀²)·ε₀/√(D−1)} ≤ 2exp(−c₀ε₀²)` — 誤差は **O(1/√D)** の sub-Gaussian 集中。コードは `fac.error = 2·max_x1·√((dist/x0)²−dist²)`（`max_x1=1.9/√(B−1)`）を **片側 lower confidence bound** として持ち、**exact re-rank 前の pruning に使う**（estimator は filter であり最終距離ではない。survivor は必ず raw float で `sqr_dist` 再計算）。この bound は情報理論下界 Ω(1/√D) に一致（asymptotically optimal）。
- **Per-vector メタデータ:** D-bit code + `x₀`(float) + `‖o_r−c‖`(float)。ディスク保存は code + `dist_to_c` + `x0` の 2 float/vec。
- **Extended（multi-bit）RaBitQ（2409.09913）:** ±1/√D の binary codebook を **B-bit uniform grid** に一般化。同じ unbiased estimator の形を保ち、内積が **古典 scalar quantization + RaBitQ 正規化** に一致 → 既存 SQ kernel にそのまま乗る。誤差は **1 bit 追加ごとに半減**（`ε<2^(−B)·5.75/√D`）。報告値: **B=5(~6.4× 圧縮)→recall>95% を re-rank 無しで、B=7(~4.5×)→>99%**。利得は **2–6 bit 域**が最大。
- **FastScan（SIMD）:** 既定は **Faiss FastScan 型 LUT-shuffle**（`_mm256_shuffle_epi8`, 32 vec/block, 4-bit LUT）。別に AND+popcount 経路あり。原 repo は AVX2 のみ（RaBitQ-Library に更に広い実装）。

### ArcFlare への含意（= sign-tier に何が足りないか）

ArcFlare の tier1（`AsymDist.hpp`）は **既に RaBitQ 1-bit estimator**：`tier1_adc = 2·sum_pos − q_sum`（VNNI `vpdpbusd`）を `RABITQ_SCALE/(127·√D)` でスケール、full ADC = `‖r_q‖² + ‖r_x‖² − 2·q_norm·x_norm·RABITQ_SCALE·adc/(127·√D)`。回転は SRHT（`SRHT.hpp`、構造化 Hadamard、O(D log D)）を全ベクトルに適用済み。

**決定的 delta = per-vector `x₀` の欠如:**
- ArcFlare は `RABITQ_SCALE=√(π/2)≈1.2533 = 1/E[x₀]`（**x₀ の母平均 ≈0.8 をハードコード**、コメントも `E[⟨q,sign(x)⟩]=√(2/π)` と明記）。→ **per-vector には biased**（回転に対する期待値でのみ unbiased）。
- 真の RaBitQ は per-vector `x₀=⟨ō,o⟩` を保存 → **unbiased** かつ **`fac.error` を計算可能**。`VectorRecord`（38B: tier1/tier2/norm_fp16/centroid_id）に **`x₀` フィールドが無い**（grep 確認済）ため、現状は confidence-based の re-rank pruning が原理的に不可能。
- **回転資産は充足:** SRHT は RaBitQ の random rotation を **より高速に**（O(D log D) vs QR の O(D²)）代替可能。`SRHT::apply` は D=128/256/512 の in-register SIMD 特殊化あり、diagonal が serialize 済。RaBitQ 導入で新規回転コードは不要。
- **Extended RaBitQ 未導入:** tier1 は 1-bit 固定、tier2 は別種（PCA top-32 の 4-bit PQ codebook）。unified な B-bit RaBitQ（unbiased estimator + tight bound + SQ kernel 互換）は無い。

**confidence: HIGH**（RaBitQ 数学は論文↔コード相互検証済、ArcFlare の x₀ 欠如は grep/コード確認済）。ただし「x₀ 導入が glove の recall を実際に上げるか」は §5 で別途論じる（filter 飽和のため限定的の可能性、confidence MED）。

---

## 2. SymphonyQG（graph + RaBitQ 統合）

### 事実（一次ソース: arXiv 2411.12229 SIGMOD'25, ACM 10.1145/3709730 / github.com/gouyt13/SymphonyQG → VectorDB-NTU/RaBitQ-Library）

- **inline co-located layout（核心）:** 各 vertex は **1 本の連続 row**：
  `[ raw vector (dim) | 全隣接の packed RaBitQ codes | Factors | neighbor IDs ]`
  offset は純粋な算術（`code_offset_=dim`, `factor_offset_`, `neighbor_offset_`, `row_offset_`）。1 ノード訪問 = **1 回の逐次スイープ**（自ノードへ exact L2 → 隣接 codes を FastScan → ID gather）。**隣接コード取得のための random jump がゼロ**。index コスト `n·(32D + 32R + D·R)` bit（R=degree）。Factor=3 float（`triple_x, factor_dq, factor_vq`）。
- **RaBitQ ⊗ FastScan:** RaBitQ は 1 bit/dim。FastScan の 4-bit LUT slot を **連続 4 次元の 1-bit を 1 sub-quantizer** として転用（`num_codebook=padded_dim/4`）。query は 6-bit SQ（`QG_BQUERY=6`）で LUT を additive 構築。block=32 vec、nibble 転置、`_mm512_shuffle_epi8`。`padded_dim%64==0`、degree は 32 の倍数、**AVX-512 必須**。int16 accumulator → RaBitQ estimate (`appro_dist ≈ triple_x + sqr_y + factor_dq·width·(2·popcnt−sumq) + factor_vq·vl`)。
- **implicit re-ranking（明示 rerank 無し）:** NGT-QG の random-access bottleneck を排するため **専用 rerank pass を持たない**。ノードを pop/visit した時に **自ノードの exact 距離**（`l2_sqr`）を計算し result pool を seed。隣接は approximate(RaBitQ) のまま traversal を駆動。→ result set に入る頂点は既に exact 距離を持つ（「訪問時に無料で exact が付く」）。より高 bit code も rerank-N 設定も無い。
- **graph:** NSG 型（random init → 3 iter refine + RNG-style occlusion prune、`add_pruned_edges` は cosine 閾値を binary search で backfill）。degree `R` は 32 の倍数、default 32、評価は {32,64,128}。全頂点を厳密に R 本に padding。
- **数値:** 論文の headline = **95% recall で最強 baseline(Glass/NGT-QG)比 1.5–4.5× QPS、HNSWlib比 3.5–17×**（MSong/SIFT/Deep/GIST/ImageNet/TINY/100M系）。**GloVe-100/NYTimes は arXiv v1 の表に無い** — 「glove/nyt リーダー」評は ann-benchmarks public leaderboard と VIBE(arXiv 2505.17810) 由来。VIBE では 12 dataset 中 5 で最高 throughput（Glass は 4）、recall>90% 帯で SymphonyQG/Glass/NGT-QG が最速群、かつ query 難度に対する recall 頑健性が Glass/LoRANN より高い。

### ArcFlare への含意

**SymphonyQG のアーキテクチャは大部分が実装済み。** `SoAGraph.hpp` に:
- `rpq_blocks_`: 各ノードの隣接 RoutingPQ 4-bit code を 16-wide block に pack（`((M+1)/2)*16` B codes + 32B の 16×bf16 融合 norm）、`gpq4_batch_*` FastScan LUT16（AVX2+AVX512BW）で 16 隣接を一括採点、`prefetchRoutingPQ` で prefetch。**= SymphonyQG の inline FastScan と同型**。
- `neighbor_codes_`: 隣接の sign_mag code を CSR で co-locate、`signDist`（重み付き Hamming）で逐次採点。

**delta（正統 SymphonyQG との差）:**
1. **量子化器:** SymphonyQG の inline code は **1-bit RaBitQ + Factor（unbiased + error bound）**。ArcFlare の `rpq_blocks_` は **PQ dist-LUT**（per-vector x₀ 無し・error bound 無し）。→ inline block に RaBitQ Factor を持たせれば ScaNN/SymphonyQG 級の estimator になる。
2. **re-ranking:** SymphonyQG は **implicit rerank**（訪問時 exact、追加 gather ゼロ）。ArcFlare は beam 後に fp16 exact rerank（`raw_flat_` への random gather）。Round-3 で「survivor 率が高いと rerank が支配」と判明済 → implicit rerank は glove/nyt に直接効く可能性。
3. **layout 密度:** SymphonyQG は raw vec+codes+Factor+ID を **1 row**（indirection ゼロ）。ArcFlare は `rpq_blocks_`（`rpq_offsets_` 経由 1 段 indirection）と `raw_flat_`（別配列）が分離。→ 完全な 1-row 化は cache miss を更に減らせるが、動的 insert/remove との両立設計が要る。

**confidence: HIGH**（layout/scan/rerank/graph はソース確認済）。GloVe-100 の正確な QPS@recall は **MED-LOW**（論文に glove 表無し、leaderboard 数値は未取得）。

---

## 3. NGT-QG（quantized graph）

### 事実（一次ソース: github.com/yahoojapan/NGT — `QuantizedGraph.h`, `Quantizer.h`, `GraphOptimizer.h`, `bin/qbg/README.md`; Iwasaki&Miyazaki 2018 ONNG）

- **QG 構造:** 量子化器 = **Product Quantization**（optional 学習 rotation `-P` = OPQ 型）。**16 centroids/subvector = 4-bit code**（16 は vpshufb LUT 幅）。default `localDivisionNo=8`、高次元は `dimensionOfSubvector=2`（GloVe-100→~50 subvec）。圧縮 ~1/32。
- **配置:** `QuantizedNode{uint32_t* ids, void* objects}`。`objects` = その node の隣接の **FastScan 転置 PQ codes**（別 heap alloc）。code は **source node ごとに複製**して co-locate されるが、**単一 row への interleave ではなく別 alloc への pointer chase**（= SymphonyQG が消した余分な 1 hop）。転置 block: `blkNo*alignedBlockSize + SIMD_BLOCK_SIZE*subvectorNo + block + nodeInBlock*4`。
- **scan & prefetch:** FastScan vpshufb（`NGTQ_SIMD_BLOCK_SIZE=32` AVX512 / 16 AVX2）。LUT は **uint8 量子化**（per-subspace min/offset + scale/255、global scale/offset で uint16 累積に収める）。prefetch は積極的: `prefetchShort()` が隣接 code blob 全体を scan 前に T0 prefetch、kernel 内でも次 LUT stride を prefetch、refine で raw object を i+2/i+10 先読み。fast path = `searchQuantizedGraphUsingDistanceSorter`（uint16 距離、integer `explorationRadius`、epoch-based visited）。
- **glove 1T で速い理由:** base graph = **ONNG**（`numOfOutgoingEdges=10, numOfIncomingEdges=120` → 高 in-degree を out-edge に反転 + `adjustPathsEffectively` 推移辺除去）。**広い fan-out を 1 回の batched FastScan で安価に評価**し、**integer explorationRadius（k 番目 best から更新）で大半を heap 前に枝刈り** → 「高次数グラフの選択的走査」= 高次数はグラフ構造由来、走査は radius bound で安い。QG build `-E` は 16 の倍数（ann-benchmarks default 128 → ~4 FastScan block/node）。
- **re-ranking:** **明示 exact rerank あり**（`resultExpansion`/`-p` default 3.0）: PQ 距離で `size*3` 候補収集 → raw vector で exact 再計算（prefetch 付） → truncate。この random-access が SymphonyQG が消した bottleneck。

### ArcFlare への含意

- ArcFlare の competitor-matrix「ONNG graft 実験は否定的（glove 1T は hnsw-graft と同値 0.9924@200）、NGT の優位はグラフでなく走査方式」と本調査は完全一致: **NGT の 2x は quantizer でも graph でもなく traversal policy（広 fan-out を FastScan で安価評価 + integer-radius early bound）**。
- ArcFlare は既に (a) 隣接 co-located FastScan（`rpq_blocks_`）、(b) FINGER 三角不等式 edge-length 枝刈り（`edge_lens_`, `buildEdgeLens`）を持つ。不足は **NGT-QG の DistanceSorter 型 integer-radius bounded traversal**（現 beam は signDist/fp16 で隣接評価、integer-radius 早期棄却ループが無い）。
- **含意:** RaBitQ/SymphonyQG 単体では glove 1T の NGT gap は埋まりにくい。埋めるなら **「co-located block を全隣接 FastScan → integer-radius で早期 bound」の探索ループ**（quantizer 変更でなく search 変更）が本命。

**confidence: HIGH**（構造/PQ/SIMD/prefetch/rerank/ONNG degree はソース確認）。「selective traversal」framing は MED（コード+Iwasaki 記事からの推論）。

---

## 4. Glass（SQ8U + refine）

### 事実（一次ソース: github.com/zilliztech/pyglass @ d2296ec / helpa SIMD）

- **SQ8U = Uniform（単一 global scale）の signed int8**（affine[0,127] / sym[-127,127]、7-bit magnitude で headroom 確保）→ **純整数 SIMD**（`l2a_s7_s7`/`dot_s8_s8`, VNNI `vpdpbusd`, 64 dim/512bit）。plain SQ8 は per-dim scale ゆえ fp32 dequant に落ちる。**SQ4U**（4-bit uniform, `l2a_u4_u4`, 128 dim/512bit）が最速 search codec。README 指針「**SQ8U で index、SQ4U で search**」。
- **refine（2 段 approximate→exact）:** `Refiner` が inner searcher の返す `reorder_mul·k` 候補を高精度 codec で再採点し top-k。`reorder_mul` = **SQ8U/SQ4U/PQ8 で 1.5×**、SQ2/SQ1 で 3.0×。refine 既定は **FP16**（`l2a_fp16_fp16`, native `_mm512_fmadd_ph` or vcvtph→fp32）。refine loop は次候補 code を prefetch。
- **graph:** default **HNSW R=32/efC=200**（vendored hnswlib、base 層を fixed-degree `Graph<int32>` に flatten）。NSG/SSG も可。**graph reorder / GraphOptimizer は無い**（node ID 不変、edge は 64B-aligned な N×K int32 連続配列）。
- **sift 1T で速い理由:** (1) quantized-first traversal（SQ8U=128B/2 line vs fp32=512B → touch cache line ~4-8× 減）、(2) **auto-tuned two-tier software prefetch**（`Optimize()` が 1000 query で prefetch 深さ `po`(隣接何個先) / `pl`(code 何 cacheline) を grid search）、(3) integer VNNI codec、(4) flat/aligned/fixed-degree 隣接（`graph.prefetch` で edge list 一括先読み）、(5) bitset visited（`Bitset<uint64>` memset、hnswlib の versioned pool より軽い）、(6) LinearPool（sorted array + binary-search insert、pop は id 上位 bit で checked mark）。

### ArcFlare への含意

- Glass の sift 1T 0.995 帯 1.3x 優位は **quantizer でなく engineering**（prefetch auto-tune + tight search loop + bitset）。ArcFlare は SQ8/SQ4/SQ2 sidecar（`dot_s8_s8` VNNI, batch 8x/16x/32x）、`prefetchRoutingPQ`/`prefetchOffset` を既に持つが、**Glass 型の prefetch 深さ auto-tuner（`Optimize()`）は無い**。
- **低コストの勝ち筋:** `po`/`pl` 相当の prefetch 深さ auto-tuning を追加すれば sift 1T Glass gap を縮められる可能性（RaBitQ 非依存の別レバー）。SQ8U「uniform-scale int8」自体は ArcFlare の SQ8（`sq8_encode_sym` per-vector max scale = ほぼ uniform）と近く、大きな delta ではない。

**confidence: HIGH**（codec/refine/prefetch/kernel はソース確認）。「なぜ速いか」の因果重み付けは MED-HIGH（機構はコード確認、相対寄与は未ベンチ推論）。

---

## 5. ArcFlare 統合評価

### 5(a) RaBitQ estimator を sign-tier 置換として導入する変更範囲

- **rotation:** SRHT を流用可（新規回転コード不要、O(D log D) で QR より速い）。SRHT diagonal は既に serialize 済。**流用可否 = 可**。
- **estimator 置換:** `RABITQ_SCALE`（定数 √(π/2)）→ **per-vector `x₀=⟨ō,o⟩`** に置換。変更点:
  - build 側: 各ベクトルの sign code 生成時に `x₀=⟨ō,o⟩` を計算・保存（`Index.cpp` の `buildMultiTier` / tier1 encode 経路）。
  - 保存: `VectorRecord`(38B) に `x₀` を fp16 で追加（+2B → 40B）**または** 独立 sidecar `mt_rabitq_x0.bin`。`VectorRecordView`/`vrec_stride` と `loadVrecords` の header 検出（`hdr[1..3]`）を拡張。
  - estimator: `AsymDist.hpp` の full ADC 式で `RABITQ_SCALE` を per-vector `1/x₀` に差し替え、`fac.error` 相当の bound 項を追加。
  - 利用: scan_tier/beam の rerank gate に **confidence-based skip**（`est − y·error > τ_k` なら fp16 rerank 省略）を追加。
- **変更範囲: 中規模**（build encode + `AsymDist.hpp` estimator + VectorRecord/format + rerank gate + unit test）。既存の VNNI `tier1_adc` kernel はそのまま使える（scale が per-vector になるだけ）。

### 5(b) SymphonyQG 型「隣接に量子化コード inline」を SoAGraph に載せる変更範囲

- **既に載っている**（`rpq_blocks_` = 16-wide FastScan block + 融合 bf16 norm + prefetch；`neighbor_codes_` = sign_mag co-located）。**新規統合は不要**。
- **delta 実装（正統 SymphonyQG 化）:**
  1. `rpq_blocks_` の PQ code を **RaBitQ 1-bit code + per-block Factor** に置換 or 併設（block layout に Factor 3-float/neighbor を追加、`buildRoutingPQ` 拡張）。
  2. **implicit rerank** 化: beam/scan_tier で「訪問ノードの exact 距離を visit 時に計算し result pool を直接 seed、隣接は approximate のまま traversal 駆動、末尾の fp16 rerank gather を撤去」。`Index.cpp:3900-3961`（co-located sequential scoring）と rerank 経路の改修。
- **変更範囲: 中〜大**（block layout + build + search loop 改修。動的 insert/remove の block 再構築（`buildNeighborCodes`/`buildRoutingPQ` は load 後再構築）との両立に注意）。

### 5(c) 期待効果の見積り（負けセルへの効き）

| 負けセル | 律速 | RaBitQ/SymphonyQG の効き | confidence |
|---|---|---|---|
| **glove-100 mid 対 ScaNN 2.6-3.2x** | scan-cost（Round-3/4: filter は m=64 D_sub=2 で飽和、AVQ は no-op、coverage×scan 律速） | **間接的に効く**: (i) RaBitQ 1-bit code は PQ 4-bit より scan 安い（1bit/dim）、(ii) implicit rerank で fp16 gather 撤去（Round-3「survivor 高で rerank 支配」に直撃）。ただし **filter 品質向上（unbiased）は飽和済みで recall 余地小** — 勝ち筋は「同 recall を安く」であって「recall を上げる」ではない | **MED** |
| **glove-100 1T 対 NGT-QG 2x** | traversal policy（ONNG graft 否定的 = グラフでなく走査） | **単体では弱い**: NGT の優位は integer-radius bounded wide-fanout traversal。RaBitQ co-location は前提を満たすが、**別途「全隣接 FastScan + integer-radius early bound」探索ループ**が必要 | **MED-LOW** |
| **sift 1T 0.995 対 Glass 1.3x** | engineering（prefetch auto-tune） | **RaBitQ 非依存**: Glass 型 prefetch 深さ auto-tuner が本命。RaBitQ x₀ の error-bound rerank skip は僅かに寄与 | **MED**（別レバー） |
| 全帯（横断） | — | x₀ 導入で estimator が unbiased + bound 可能 → **confidence rerank skip** が全 dataset で rerank コスト減。B1(4-bit fastscan) と直交して積める | **MED-HIGH** |

**総括:** RaBitQ/SymphonyQG は glove を「recall 向上」でなく「**同 recall を安く（scan 1bit 化 + implicit/skip rerank）**」で攻める手段。Round-4 の「glove は scan-cost 律速」と整合し、B1（4-bit fast-scan port5 削減）と相補的。glove 1T の NGT gap は quantizer でなく traversal 改修が必要（別項目）。

### 5(d) index フォーマット変更の互換性リスク

- ArcFlare の multi-tier format は **versioned**（`mt_meta.bin` の `meta_version` 1-4、sidecar `.bin` 群、単一ファイルは `kPropMagicFp16` + `prop_size` skip で forward-compat）。`loadVrecords` は header 検出 + legacy(38B) fallback を持つ。
- **低リスク（additive sidecar）:** `x₀` を新規 sidecar `mt_rabitq_x0.bin` として追加、`meta_version` を 5 に上げ、旧 index は x₀ 欠如時に `RABITQ_SCALE` 定数へ fallback。→ 後方互換維持、既存 index 無効化なし。
- **中リスク（VectorRecord 拡張）:** 38B→40B の layout 変更は `vrec_stride`/`static_assert`/`loadVrecords` header 分岐の更新が要る（header 検出があるので破綻はしないが要慎重）。
- **高リスク（Extended RaBitQ / RoutingPQ 置換）:** codebook + codes の再構築が必須（`mt_routing_pq_*.bin` 総入れ替え、全 index rebuild）。動的更新の block 再構築経路も要検証。**index 再構築を伴うため B1/B2 マージ後に着手判断**（Round-5B doc の方針通り）。

**confidence: HIGH**（format/version はソース確認済）。

---

## 6. 一次ソース一覧

- **RaBitQ (1-bit):** Gao & Long, SIGMOD'24, arXiv **2405.12497**, DOI 10.1145/3654970 / repo `github.com/gaoj0017/RaBitQ`（`data/rabitq.py`, `src/space.h` `ip_bin_bin`/`ip_byte_bin`, `src/ivf_rabitq.h` `Factor`/`scan`/`fast_scan`, `src/fast_scan.h`）。
- **Extended RaBitQ (B-bit):** SIGMOD'25, arXiv **2409.09913** / `github.com/VectorDB-NTU/Extended-RaBitQ` → `github.com/VectorDB-NTU/RaBitQ-Library`。
- **SymphonyQG:** Gou/Gao/Xu/He/Long, SIGMOD'25, arXiv **2411.12229**, DOI 10.1145/3709730 / `github.com/gouyt13/SymphonyQG`（`symqglib/qg/qg.hpp` inline row + `search_qg`, `qg_scanner.hpp` `appro_dist_impl`, `quantization/fastscan_impl.hpp`, `rabitq.hpp`, `qg_builder.hpp`, `common.hpp` `QG_BQUERY=6`）。
- **NGT-QG:** `github.com/yahoojapan/NGT`（`lib/NGT/NGTQ/QuantizedGraph.h`, `Quantizer.h` `NGTQ_SIMD_BLOCK_SIZE=32`/`operator()` vpshufb, `GraphOptimizer.h` ONNG out=10/in=120, `bin/qbg/README.md` `-p` rerank 3.0）; Iwasaki&Miyazaki 2018 ONNG; Iwasaki QG Medium 記事。
- **Glass:** `github.com/zilliztech/pyglass` @ d2296ec（`glass/quant/sq8u_quant.hpp`/`sq4u_quant.hpp`, `calibrator.hpp`, `searcher/refiner.hpp`, `graph_searcher.hpp` `Optimize`/`get_refine_factor`, `simd/prefetch.hpp`, `third_party/helpa/.../x86/{l2,dot}_impl.hpp` `l2a_s7_s7`/`l2a_u4_u4`）。
- **ベンチ:** VIBE arXiv **2505.17810**; ann-benchmarks glove-100-angular leaderboard。
- **ArcFlare 現状（read-only 確認）:** `AsymDist.hpp`(RABITQ_SCALE, tier1_adc VNNI), `AsymDistTable.hpp`(compute_residual_and_tier1, tier2 LUT), `VectorRecord.hpp`(38B tier1/tier2/norm/cid, **x₀ 無し**), `SignDistance.hpp`(重み付き Hamming), `SoAGraph.hpp`(`rpq_blocks_`/`neighbor_codes_`/`edge_lens_`/prefetch), `RoutingPQ.hpp`(gpq4 FastScan LUT16), `SRHT.hpp`(構造化 Hadamard), `Index.hpp/.cpp`(SQ8/4/2 sidecar, multi-tier meta_version 1-4)。

---

## B3 設計への推奨 — 統合すべき要素 top-3 と概算工数

**方針:** ArcFlare は既に RaBitQ 1-bit estimator と SymphonyQG co-location を持つ。最大レバーは「**新規手法の移植**」でなく「**既存の RaBitQ を正統版に近づける（per-vector x₀ + implicit/confidence rerank）**」と「**glove 1T 用の traversal 改修**」。B1（4-bit fast-scan）と直交して積める順に:

### 推奨1（本命・低リスク）: per-vector RaBitQ `x₀` factor + error-bound rerank gate
- **内容:** 固定 `RABITQ_SCALE` → per-vector `x₀=⟨ō,o⟩`（fp16 sidecar `mt_rabitq_x0.bin`, meta_version+1）に置換。tier1_adc を unbiased 化し、`fac.error` 型 O(1/√D) bound で **confidence-based rerank skip** を実装。SRHT 流用。
- **効く負けセル:** 全帯の rerank コスト減（Round-3「survivor 高で rerank 支配」に直撃）、glove mid の「同 recall を安く」。
- **互換性:** additive sidecar ＋ 旧 index は定数 fallback → **後方互換維持・rebuild 不要**。
- **概算工数: 中（~1.0-1.5 週）** — build encode + `AsymDist.hpp` + format + rerank gate + TDAD unit（既存 VNNI kernel 流用）。
- **confidence: MED-HIGH**（機構は確実に効く、glove の recall 上げ幅は飽和のため保守的に）。

### 推奨2（中レバー・中リスク）: SymphonyQG 型 implicit re-ranking を既存 co-located block に適用
- **内容:** `rpq_blocks_`/`neighbor_codes_` を使う beam/scan_tier で「訪問ノードの exact 距離を visit 時に計算 → result pool seed、隣接は approximate のまま traversal、末尾 fp16 rerank gather を撤去」。推奨1 の Factor と組めば隣接距離が unbiased+bounded。
- **効く負けセル:** glove-100 mid（rerank random-access 撤去）、glove 1T（一部）。
- **概算工数: 中〜大（~1.5-2.5 週）** — `Index.cpp` co-located scoring + rerank 経路の search-loop 改修、動的更新との両立検証。
- **confidence: MED**（SymphonyQG の主要 win 源、ただし ArcFlare の beam は既に co-located 済ゆえ増分は要実測）。

### 推奨3（高天井・高コスト、B1/B2 マージ後にゲート判断）: Extended（multi-bit）RaBitQ code を scan tier / co-located block へ
- **内容:** RoutingPQ 4-bit PQ dist-LUT を **B-bit(3-4bit) Extended-RaBitQ code**（unbiased estimator + tight bound、codebook-free grid encode）に置換/併設。既存 FastScan LUT16 ＋ B1 の uint8 飽和加算 kernel にそのまま乗る。recall-per-scanned-byte 向上で glove mid の scan-cost に直撃。
- **効く負けセル:** glove-100 mid（scan 経済 + estimator 品質）。
- **互換性:** codebook+codes 再構築 → **全 index rebuild 必須**（高リスク、長時間ジョブ）。
- **概算工数: 大（~2-4 週 + rebuild）** — 新 codec + encode + 全 dataset rebuild + 動的更新 block 再構築検証。
- **confidence: MED**（Extended RaBitQ の 2-6bit 域利得は論文実証、ただし glove の filter 飽和ゆえ「安く」寄与が主、「recall 上げ」は限定的）。

**補足（RaBitQ 非依存の別レバー、B3 スコープ外だが記録）:**
- glove 1T の NGT gap は **integer-radius bounded wide-fanout traversal**（NGT-QG の DistanceSorter 型）が本命 — quantizer でなく探索ループの項目。
- sift 1T の Glass gap は **prefetch 深さ auto-tuner**（Glass `Optimize()` の `po`/`pl` grid search 相当）が本命 — これも quantizer 非依存。

**着手順の提言:** 推奨1（低リスク・後方互換・全帯寄与）を B1/B2 と並行で先行 → 推奨2（implicit rerank）→ 効果を実測して 推奨3（rebuild 判断）。glove 1T/sift 1T の残 gap は上記「別レバー」で別プロジェクト化。
