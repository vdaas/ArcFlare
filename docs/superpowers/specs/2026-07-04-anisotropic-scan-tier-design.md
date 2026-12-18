# Anisotropic LUT16 Scan Tier (WS-A) — Round-3 Design

**Goal:** GloVe-100 / NYTimes の中 recall 帯（0.90-0.99）で ScaNN（glove 1T 0.946@3895, 0.992@1183）を上回る。ArcFlare に ScaNN 級の partition-scan 検索モードを追加する。

**Architecture（4段、ScaNN 対応表は competitor-data/ の調査 JSON 参照）:**

- **A3: dynamic-epsilon top-N scan（query側・最優先）**
  既存 gpq4 LUT16 スキャンの出力処理を「scored 全 emit → nth_element → fp16 rescore」から
  「進化する閾値 ε（現 top-N 境界）で SIMD 比較 → bitmask compaction で生存者のみ push」へ置換。
  ScaNN の FastTopNeighbors 方式: int16 域で ε を再量子化し、大半の block を 1 回の vpcmp で棄却。
  新検索モード `scan_tier`（graph beam なし）: route → leaves scan → top-`reorder` → fp16 rerank。
  実装は新 TU（src/ScanTier.cpp）に分離し、Index.cpp へのフックは最小限（WS-B と衝突回避）。
- **A2: LUT int8 量子化の外れ値耐性**
  現行: uint8 global-range。→ multiplier = int8_max / |lookup| の quantile(≈0.99) + clamp、bias=+128、
  block ごとの bias 累積は最後に num_blocks*128 を一括減算。int16 累積は M≤258 block で安全（現行 M≤128）。
- **A1: anisotropic RPQ 訓練（build側）**
  η = (d_sub−1 は次元でなく全体 d−1)… 正確には η=(d−1)·(T²/||x||²)/(1−T²/||x||²)、angular 正規化で
  η=(d−1)T²/(1−T²)。T=0.2, d=100 → η≈4.125。
  割当: min-L2 でなく非等方損失の coordinate descent（≤10 ラウンド）。
  重心更新: Thm4.2 の閉形式（D_sub×D_sub ソルブ。dims_per_block=2 → 2×2 で自明）。
  既存 train_weighted を拡張し `avq_threshold` ビルドパラメータを追加（NaN=従来動作）。
- **A4: 統合** — SearchParameters に scan_tier/reorder_n、bench CLI、python binding、algos.yaml。
  対象インデックス: glove/nyt の K=4096 rpq64（構築済み）→ A1 適用時は rebuild_routing_pq(64, T=0.2) で再訓練。

**Success Criteria:**
1. glove-100 1T: recall≈0.95 で ≥3000 QPS（現状 1090 / ScaNN 3895）、0.99 で ≥1100（ScaNN 1183 同等以上）
2. nytimes 1T: 0.977 で ≥470（ScaNN 468 超え）
3. 80T: glove 0.96 帯で ≥60k（ScaNN 79360 の 75%以上を中間目標、最終は超え）
4. 既存 beam モード全データセットに回帰なし
5. AVX2 実装 + AVX512（icelake-server）コンパイル & 同型実装

**実装順:** A3（既存等方コードで scan_tier の器を作り実測）→ A2 → A1（インデックス再訓練）→ A4 sweep。
A3 時点の中間判定: K4096 rpq64 等方コードで 0.93@2500+ 出れば A1 で目標到達見込み。

**Scope:** src/ScanTier.cpp（新規）、include/arcflare/{RoutingPQ,Index,SearchContext}.hpp、
KMeansCentering/RoutingPQ 訓練コード、cmd/sub_bench.hpp、sdks/python、algos.yaml。

---

## Round-3 実測所見（WS-A, glove-100-angular, 同一機）

**A3（scan_tier 実装・等方コード実測）:** アーキテクチャ（centroid route → gpq4 LUT16 dist スキャン → dynamic-ε top-N → fp16 rerank）は正しく動作。ただし **filter 品質は RPQ の D_sub に強く依存**:
- K4096 rpq64（D_sub=2）: filter ほぼランダム（0.0078@sr300、coverage 天井は rerank-all で 0.87）。※当初 D_sub の問題と誤認したが下記の通り別要因。
- K1024 rpq m=96（D_sub=1）: filter は機能（0.594@sr300、天井 0.86）。
- **中間判定: 等方コードで 0.93@2500 未達。**

**A1（ScaNN AVQ 実装・include/arcflare/AnisoPQ.hpp）:** score-aware anisotropic quantization を忠実実装（full-x parallel 結合の coordinate-descent 割当＋Thm4.2 閉形式 D_sub×D_sub 重心解、η=(d−1)T²/(1−T²)、avq_threshold=NaN で min-L2 とビット一致）。**但し glove では recall に対し no-op**:
- K1024 を **m=64（D_sub=2）** で再訓練すると min-L2 filter が既に coverage 天井に飽和（sr=300≈ceiling）。AVQ(T=0.2) は min-L2 と全 np で recall 一致（0.9112/0.9373/0.9699 @ np 64/100/200）。corr 診断では AVQ は filter を僅かに鋭化（目的関数は正しく最適化）するが recall 余地ゼロ。
- **真の filter 梃子は m（D_sub 1→2）だった**（AVQ ではない）。旧 K1024 m=96(D_sub=1) の弱い filter は D_sub=1 のスカラ量子化が原因で、m=64(D_sub=2) で解消。**bottleneck は filter 品質から coverage(np) と scan コストへ移行**。

**rebuildRoutingPQ の BAPQ/SAQ 整合バグ（A1 で発見・修正済）:** 旧 rebuildRoutingPQ は raw xrot 部分空間で学習/encode し bapq_perm_/saq_rots_ を無視 → BAPQ/SAQ 索引で query LUT と desync（scan 破綻）。buildMultiTier と同一パイプライン化（BAPQ 再利用＋SAQ を新 m 用に再計算）で修正。**旧 AF_RPQ_ANISO_POWER 経路は BAPQ/SAQ 索引で信頼不能だった**（bench_aniso_rpq の power sweep も同様）。

**A4（三角不等式枝刈りの partial-probe 拡張）— 高次元での限界:** WS-C の super-centroid 三角枝刈り（nearest_full_bounded, K≤1024 top-1）を nearest_n_fp16（top-N）へ厳密拡張。**128次元 glove では route をほぼ削減できない（274→~250µs、np 非依存）**: 高次元では super 半径 R_s が緩く、境界 `dq_s − R_s > (N位距離)` がほぼ成立しないため大半の centroid を走査せざるを得ない（次元の呪い）。低次元/小K/top-1（WS-C 用途）では有効。→ **route の実削減には centroid-LUT16（centroids を RPQ 符号化し gpq4 LUT16 で走査）が必要**。三角枝刈りコードは正確・無害のため残置。

**SOAR 被覆（軽量パス, enableSoarSecondary + has_soar_ opt-in）:** ※現行コードの SOAR は非機能スタブ（has_soar_ を有効化する経路が無く buildMultiTier の secondary_cid 計算はデッドコード）だったため、load 済み索引に in-memory で secondary 割当を付与する軽量パスを新設。(a) 単純第2近傍 spill / (b) ScaNN 直交残差。**評価は等スキャン量比較（SOAR np=N vs 非SOAR np=2N）で recall-per-scanned-byte を判定**。
- **coverage 品質は向上**（等スキャン比較で recall↑、かつ **直交(b) > 単純(a)** が一貫＝ScaNN 機構は機能）: 例 ~64clu で 非SOAR np=64 0.9112 < SOAR-a np=32 0.9160 < SOAR-b np=32 0.9191。gain は +0.005〜0.010（低〜中 recall で最大、高 recall で飽和）。
- **但し recall-vs-QPS フロンティアでは Pareto 中立〜微負**: SOAR の ~15% scan/dedup オーバーヘッドが coverage 利得を相殺。同 recall では非SOAR の高 np の方が同等以上に速い（0.937: 非SOAR 1098 vs SOAR-b ~976 QPS / 0.97: 671 vs 592）。
- **結論（glove）**: 本 glove ワークロードでは AVQ・SOAR とも frontier を動かさず。frontier は **m=64（D_sub=2）＋ np** で決まり、**scan コスト律速**（partition 全走査は高 recall で graph walk より本質的に仕事量大）。T=1 ベスト: 0.9373@1098 / 0.9699@671（ScaNN 0.946@3895 / 0.992@1183 に QPS で及ばず ~3-4x）。

**NYTimes 横展開（D=256, D_sub=4, scan_tier+SOAR-b+m=64）— scan_tier の最良ケース:**
- **SOAR-b が明確に効く**（glove と違い）: no-SOAR np=100 sr1000 0.9264 → SOAR-b 0.9497（+0.023）。D=256 で partition 被覆が spill の恩恵大。filter も未飽和（sr↑で改善）。
- **1T**: 0.9613@439 / 0.9708@280 / 0.9719@231（ScaNN 0.960@756 / 0.977@468 / 0.985@285 に対し ~40-50% 遅い）。
- **80T**: 0.9708@**7176** / 0.9719@**7459**（ScaNN 0.977@8285 に対し 0.977 帯で **~13% 差**まで接近）、mid-recall は 0.9264@**46361** と大幅上回り。
- **総括**: scan_tier は D 大・PQ 距離相関が強いデータ（NYTimes）で ScaNN に肉薄（80T ~13% 差、既存 beam の -31% より改善見込み）。glove（低相関）では scan コスト律速で不利。**scan_tier は「高 D・高スループット（多スレッド）中〜高 recall 帯」の代替モードとして有効**、beam（高 recall・低スレッド効率的）と棲み分け。AVQ は no-op、SOAR は D 大で有効、m=64（D_sub≥2）が前提。

---

## Round-4 実測所見（WS-A K1/K2 カーネル最適化, glove-100-angular, AMD Threadripper 3990X = **AVX2/no-AVX512**）

Round-3 の「glove は scan コスト律速」を受け、scan と route の2カーネルを最適化。索引 K=1024 / rebuildRoutingPQ(64) → M=64, D_sub=2, d_eff=128。AF_PROFILE 精密 A/B（同機・専有・交互計測）。

**前提の訂正**: spec の `route 263µs` は stale。merge 済み `nearest_2level` 三角枝刈り＋selective traversal で route は既に **~67µs**（大半が `buildGlobalLUT16` の LUT 構築、centroid 探索は枝刈りで極小）。scan が全体の ~87%（route 67 / scan 646 / rerank 25 µs @np100 sr300 1T）。

**K1: partial-sum 早期終了 LUT16 scan カーネル（採用）**
- 当初の承認案「int16 累積のまま ε 比較して float 変換を省略」は **scan 不変（629→631µs）**。scan は除去対象の float 変換ではなく **32-plane vpshufb 累積そのもの**が律速（compute-bound, ~5ns/code）。
- pivot: dist-LUT は全項 ≥0 ゆえ部分累積は最終コード和の**単調下界**。8-plane ごとに acc(下界) を int16 量子化 ε (`eps_q16=ceil((eps-toff)/scale)+1`, 保守 slack) と `vpcmpgtw`+movemask 比較し、全レーン棄却なら残 plane をスキップ。members は centroid 距離昇順ソート済みで遠ブロックが早期 exit。
- **recall 完全一致**: 下界棄却は {f<eps} の superset、`push_cand` が exact float `d<eps` を再チェック → heap 進化が float 経路と完全同一。実測 0.9355(np100)/0.9790(np300) ビット一致（±0）。
- **単ブロック独立 exit が最良**。4ブロック lockstep ET は **悪化(668µs)**: quad は4ブロック全滅時のみ exit、生存1レーンが3ブロックを道連れ。
- **クリーン実測（専有・交互 A/B, 1T, np100 sr300）**: scan 645.7→594.6µs（**−8%**）、QPS 1450→1564（**+8%**）、recall bit 一致。80T は thermal boost 減衰で絶対値 ±25% 変動（先行実行常勝、同一設定で 27911→17815 と −36% 減衰）が支配的だが、同順位ペア比較で K1 は +8〜13% edge を保持。
  - ※計測 hygiene 教訓: 初回 A/B は他ジョブ混走窓に重なり baseline QPS が過小（1336）→ gain を +18% と過大評価。専有再計測で **+8% に訂正**。1T は ±2% 安定、80T は必ず同順位交互×3。
- AVX512BW 同型カーネル（`gpq4_batch_i16_avx512_2block/4block`）を実装・icelake-server コンパイル確認。ET scan 本体は AVX2-256bit（icelake でも動作・正しいが、512bit ET 変種を作れば icelake perf 向上余地）。

**K2: centroid-LUT16 route（実装・検証後に削除）**
- 全 K centroid を node と同一レシピ（BAPQ→SAQ→codebook）で RPQ 符号化し LUT16 で走査、top 4·np を fp16 exact 再ランク。**機構は正しい**: exact top-np との probe_overlap **99–100%**、recall 完全不変。
- **但し全 np で route regression**: 67→96µs(np100) / 91→143µs(np300)。敗因 = merge 済み三角枝刈りで `nearest_n_fp16` が既に高速、route は centroid 探索でなく LUT build 律速。centroid 全走査＋fp16 再ランクが純粋に余計な仕事。np↑では rerank 候補 C=4·np が K に飽和し更に悪化。
- **削除**（simplicity-first、未最適化 route 索引向けの将来仮定のために死コードを抱えない）。負の結果は本節に記録。

**vs ScaNN（glove 1T ref: 0.946@3895 / 0.992@1183; 80T 0.96帯 ≥60k）— 未達**
| np | sr | recall | QPS 1T | QPS 80T(±25%) |
|----|----|--------|--------|---------------|
| 64 | 300 | 0.9100 | 2205 | ~36000 |
| 100| 300 | 0.9355 | 1564 | ~26000 |
| 150| 300 | 0.9548 | 1129 | – |
| 200| 300 | 0.9669 | 867 | ~13000 |
| 300| 300 | 0.9790 | 632 | ~7500 |
| 200|1000 | 0.9699 | 759 | ~11500 |
- 0.946 帯 ≈1200 QPS(1T) vs ScaNN 3895（**~3.2x 短**）。0.97 帯 0.9669@867 vs 目標 2267（**~2.6x 短**）。80T 0.9669@~13k vs ≥60k（**~4.5x 短**）。
- K1 の +8% は実利だが桁が違う。**Round-3 の結論（glove は scan-cost 律速で scan_tier が ScaNN に不利）を定量裏付け**。加えて本機は **AVX2（AVX512 非搭載）** で、ScaNN（AVX512 想定）に対しカーネル HW 不利が重畳。
- SOAR-b は Round-3 同様 Pareto 劣位（SOAR-b np100 0.9621@755 < 非SOAR np200 0.9669@867）。beam 経路は不変（sift np4 ef256 fp16 = 0.5224 ビット一致）。

**成果物**: K1 partial-sum ET カーネル（`RoutingPQ.hpp`: `gpq4_scan_block_i16_et_avx2` + `gpq4_batch_i16_*` AVX2/AVX512BW 同型 + i16 unit test in `test_routing_pq_kernel.cpp`; `ScanTier.cpp` scan 経路）。K2 は削除済み。
