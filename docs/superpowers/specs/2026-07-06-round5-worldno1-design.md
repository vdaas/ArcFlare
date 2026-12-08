# Round-5: World-No.1 Campaign — ET 横展開 + AVX512 本格化 → 量子化根本改良

**Goal:** ann-benchmarks 全データセット・全 recall 帯で Glass / ScaNN / NGT-QG に対し 1T・80T とも最速最高精度を達成する（負けセルで +30%〜、勝ちセルは維持）。動的更新（insert/remove）能力を全変更で保持する。本機は AVX2（Threadripper 3990X）、競技サーバーは Ice Lake AVX512 — 両 ISA を同格に最適化する。

**承認済み方針 (2026-07-06):** アプローチ A→B 連続実行 / Intel SDE 導入 OK / AVX512 性能実測手段なし（理論分析 + SDE 機能検証まで）。

## 現在の戦況（Round 1-4 実測、main=4a067b9）

| セル | 状況 |
|---|---|
| SIFT/GIST/Fashion/glove-25 80T | 勝ち（GIST は Glass 比 3-9x） |
| NYTimes mid | scan_tier で ScaNN 2x 超え（勝ち）、0.977帯 −13% |
| SIFT 1T 0.995帯 | Glass に 1.3x 負け |
| GloVe-100 mid | ScaNN に 2.6-3.2x 負け（AVX2 compute-bound 確定 R4） |
| GloVe-100 1T | NGT(ONNG) に 2x 負け |
| 動的更新 | insert 357 ops/s(1T)・remove 5.8M ops/s・recall 劣化ゼロ |

## Architecture — Round-5A（本ラウンド）

**WS-0: Intel SDE 導入**（機能検証インフラ）
- intel.com から SDE tarball を ~/.local/opt/sde に展開。`sde64 -icl -- <icelake-binary>` で AVX512BW/VBMI カーネルの実行検証を可能にする（従来はコンパイル確認のみ）。

**WS-1: K1 partial-sum ET の beam seeding scan 横展開**（1T 本命、AVX2 実測可）
- 対象: `sscan`（Index.cpp:2173 近傍、RPQ 4-bit 全 member 走査）。現状は SIMD emit + single-global gate + threshold presort のみで、partial-sum ET なし。
- 1T では seed が 74-87% を占める（glove np128: 3415/4630µs、sift np48: 1017µs）。scan_tier で実証済みの ET（dist-LUT≥0 → 部分和は単調下界 → 8-plane chunk ごとに ε 棄却）を seeding の top-ef 選抜 ε に適用。
- 不変条件: seed 選抜結果はビット一致（superset filter + exact re-check、scan_tier と同一の論証）。
- 期待: 1T QPS +20〜60%（全データセット）。SIFT 1T 0.995帯 Glass 逆転、glove 1T NGT 差 2x→縮小。

**WS-2: AVX512 カーネル本格化**（競技サーバー向け、SDE 機能検証）
- (a) ET scan カーネルの AVX512BW 512-bit 変種（2 plane/iter または 2 block/iter）— scan_tier + WS-1 seeding 両方の dispatch に接続
- (b) AVX512VBMI `vpermi2b` 64-entry LUT16 実験カーネル — ScaNN 級スキャン経済の核心仮説（128B LUT を 1 命令 lookup、Ice Lake 搭載）。命令数理論分析 + SDE 機能検証で採否判定
- (c) fp16 rerank 経路の SIMD 監査（Explore は「scalar 変換」と報告、過去監査は「F fp16系 covered」— 実コードで確定し、scalar なら AVX512F/AVX2 化）
- 検証: icelake-server コンパイル + SDE 実行（unit tests を SDE 上で全 PASS）+ 命令数/ポート圧の理論分析文書化

**WS-3: 計測**（AVX2 実測、確立済みプロトコル）
- flock -x /tmp/dig5_bench.lock、複数プロセス禁止、80T は同順位交互 A/B ×3、1T 中心
- frontier: glove/sift/nytimes/gist 1T 全帯 + 80T チャンピオン設定。競合再計測は差分確認のみ（既存 competitor-data/*.json を基準）

**WS-4: 動的更新回帰ガード**
- 各 WS マージ前に insert/insertBatch/remove の ops/s と 1% 入替 recall 劣化を main 比で確認（劣化 <5% / recall 劣化 0）

## Round-5B（A 完了後に自律継続）
- RaBitQ / SymphonyQG 型の量子化・グラフ根本改良。A の結果と DeepResearch を踏まえ、B 独自の設計フェーズ（アプローチ比較 → 設計doc → 計画）を自律実行。index 再構築を伴うため長時間ジョブ管理を含む。
- B の設計判断は A の実測（特に glove の残差構造）に依存するため、本 doc では枠のみ定義。

## Tech Stack
C++20 / CMake / AVX2・AVX512F/BW/VNNI/VBMI intrinsics / Intel SDE / ann-benchmarks HDF5 / 既存 unit suite + TDAD

## Success Criteria（Round-5A）
1. WS-1: 1T seed 時間 −30% 以上（AF_PROFILE）かつ recall 全点ビット一致、1T QPS: sift +25%↑・glove +20%↑目安
2. SIFT 1T 0.995帯で Glass 超え（≥5100 QPS 相当）または差 <10%
3. WS-2: SDE 上で全 unit suite PASS（AVX512BW/VBMI 経路実行）、vpermi2b カーネルの採否が理論+機能で文書化される
4. WS-4: 動的更新回帰なし
5. 全 unit suite PASS（AVX2 実行 + SDE icelake 実行）、beam/scan_tier 既存経路の recall 不変

## Scope
- In: 検索経路カーネル最適化、AVX512 変種、seeding ET、計測、動的更新ガード
- Out（5B へ）: 量子化方式変更、グラフ構築変更、index フォーマット変更
- Out（全体）: 公式 ann-benchmarks リポジトリへの PR、クラウド実測

---

## WS-1 実測結果 — 負の結果（seeding ET は emit 律速 baseline に勝てない）

**結論: 採用せず（全 revert）。** partial-sum early-termination (K1) を beam seeding scan
に横展開したが、AVX2 実測で **対 main net wash〜微悪**（glove np64 −2.6% QPS）。正しく動作し
recall はビット一致だが、製品として net gain が出ないため revert。構造的理由は下記 3 要因で、
うち 2 つは ISA 非依存ゆえ AVX512 でも救済見込みが低い。実装（`SeedTopKET` heap 選抜 + ET,
`AF_SEED_ET` toggle）は本節と git 履歴に記録して破棄。

### 計測規律の訂正（記録として重要）
初回中間報告の「glove scan −36.9% / QPS +29.6%」は **ET(AF_SEED_ET=1) vs heap-noskip(=0)**
の比較で、これ自体は真（ET-skip は heap 経路の全走査を −23〜−63% 削る）。しかし **heap-noskip
自体が現行 main（legacy emit+presort）より遅い**（scalar heap 構築コスト）ため製品比較にならない。
**正しい baseline は legacy = main**。自己検出し訂正済み。

### 全 A/B（1T, beam_mode=fp16, 2-pass 平均, seed µs / QPS / recall@10）
| dataset | 指標 | ET (1) | heap-noskip (0) | legacy=main (−1) | ET vs main |
|---|---|---|---|---|---|
| glove np128 | seed µs | 1081 | 1570 | 1160 | **−6.8%** |
|             | QPS     | 489  | 390  | 468  | **+4.5%** |
|             | recall  | 0.9767 | 0.9767 | 0.9767 | Δ0 |
| glove np64  | seed µs | 745  | 967  | 697  | +6.9% |
|             | QPS     | 606  | 531  | 622  | **−2.6%（悪化）** |
|             | recall  | 0.9646 | 0.9646 | 0.9646 | Δ0 |
| sift np48   | seed µs | 530  | 1200 | 520  | +1.9% |
|             | QPS     | 1740 | 803  | 1768 | −1.6% |
|             | recall  | 0.7792 | 0.7792 | 0.7749 | **+0.0043** |
| nytimes np64| —       | ET **不発火**（tombstone gate）| | 0.9043 | ~0 |

- `topk`（presort）は heap 置換で 632→0.1µs に消えるが、scan 側が heap+ET オーバーヘッドで相殺。
- **heap 置換単独（mode 0）は main 比 QPS −15〜−55%**。ET-skip がその大半を回収するが、net で
  main を超えるのは glove np128 のみ。ET on/off は全点 recall ビット一致（hard req 達成）。

### −30% 未達の構造 3 要因
1. **seeding baseline が既に emit-throughput 最速**: 現行は 4-block branch-free SIMD emit
   (`gpq4_batch_ip_4block`) + 安価な sampled-threshold presort。scan_tier の K1 が +8% 出たのは
   *baseline が既に single-block + dynamic-ε heap* だったから（ET-skip vs ET-noskip の比較）。
   seeding の baseline は速い emit なので、single-block chunked ET + scalar heap では勝てない。**ISA 非依存**。
2. **ET chunk 粒度による適用不能**: `GPQ4_ET_CHUNK=8` planes。sift の routing **M=16 → planes=8
   → chunk 1 個** ゆえ早期終了が原理的に発生しない（全 plane 累積後に 1 回判定するだけ）＝純オーバーヘッド。
   nytimes M=32→2chunk だが tombstone で不発火。glove M=64→4chunk のみ skip 可能。**ISA 非依存**。
3. **skip 率が RPQ 分離に依存**: glove は高次元・低 RPQ 分離ゆえ far block が eps を超えにくく skip 率低
   → −7% 止まり（Round-4 の「glove は scan-cost 律速」と一致）。**ISA 非依存**。

### AVX512 でも救済見込みが低い理由
legacy emit 側にも `gpq4_batch_ip_avx512_2block/4block` が既存。Ice Lake では emit と ET が
**同倍率で高速化**し相対経済は保存される。加えて要因 2・3 は ISA 非依存。∴ WS-2 の batched
512-bit ET を接続しても net 反転の見込みは低く、検証不能仮説のための toggle 温存は simplicity-first
（K2 判例）と矛盾するため不採用。

### sq4/sq8 seeding 経路（将来ラウンド再検討時の必須前提）
seeding ET を将来別 index/beam_mode で再評価する際の前提知識（コード根拠付き）:
- **seeding scan は beam_mode 非依存**。fp16/sq8/sq4/sq2 いずれでも常に RoutingPQ dist-LUT
  (`ctx.batch_lut`, `use_local_batch`) で走査する。beam_mode は **beam 展開距離のみ**を切替える
  （`batch_dist1`, Index.cpp:1787-1791）。
- single-global 経路（＝ET の適用対象）の gate:
  `global_presort_active = (use_fp16_beam || use_sq8_beam || use_sq4_beam || use_sq2_beam) && psm>0`、
  かつ `prefer_single_global = gpa && n_probe*NCS >= lp_ef*psm`。
  `use_sq4_beam = use_batch && can_sq4 && beam_mode==SQ4`、`can_sq4 = sq4_routing_build && hasSQ4()`
  （Index.cpp:1747,1761）。
- ∴ 本ラウンドの glove index（`arcflare-D100-M96-K1024-a1.40-hnswgraft-ang`）は **sq4/sq8 sidecar 無**
  → `hasSQ4()/hasSQ8()=false` → `use_sqX_beam=false` → `gpa=0` で **beam_mode=sq4/sq8 指定時に ET 不発火**
  （seeding が別経路になるのではなく、単に sidecar 欠如で gpa gate に落ちるだけ）。fp16 のみ発火。
- **sq4 sidecar 有の index（80T champion: sift/fashion/glove25 の sq4 beam）では
  `use_sq4_beam=true → gpa=1`**。psm>0 かつ prefer_single_global を満たせば ET は fp16 と同一 seeding
  経路で **自動適用可能（追加実装不要）**。ただし **適用可能 ≠ 有益**: sift routing M=16 は上記要因2
  （chunk 1 個）で skip 不可のまま。glove25/fashion は routing M 次第（M≥64 で skip 可）。80T は本
  タスク未計測（thermal ±25%、WS-3 範囲）。

### 副次知見（Round-5B へ）
- **【ET 独立の改善リード】main の sampled-threshold presort が sift np48 で recall 0.0043 を捨てている**:
  exact top-cap heap との対照で発見。現行 presort（Index.cpp:2186-2224）は n_sc>presort_cap*4 のとき
  2048 点 strided sample から cap-quantile 閾値 `thr` を 1.3x overshoot で推定→ `≤thr` を compaction
  → exact trim。この **sample が unlucky に undershoot すると `thr` が過小になり seed を取りこぼす**
  （sift: main 0.7749 vs exact heap 0.7792 = **+0.0043**）。glove では発現せず（分布依存）。
  **5B の cheap fix 候補（seed-scan 律速を崩さない範囲、ET 非依存）**:
  (i) overshoot 係数を 1.3x→~1.6x に上げる、(ii) 閾値に保守側 bias（`thr += k·sample_std`）、
  (iii) undershoot 検出時（compaction 生存数 `w < presort_cap`）に閾値を緩めて 1 回だけ再 compaction。
  いずれも O(n_sc) 1 パス追加程度で、exact heap の scalar 全 push コスト（−15〜−55% QPS）を伴わずに
  取りこぼしを縮小できる見込み。定量検証は 5B で。
- **nytimes index は load 時点で tombstone 保持**: `arcflare-nytimes256-M64-K256-a1.40-ep32-angular`
  は zero-norm angular ベクトルを含み、`fixHoleTombstones()`（Index.cpp:928-932, 4386-4403）が
  load 後にそれらを tombstone 化する（zero-norm はコサイン未定義ゆえ beam を汚染するため）。結果
  `hasTombstones()=true` となり seeding ET の no-tombstone gate が正しく発火して ET を無効化。
  由来 = データ側の zero-norm ベクトル（別途、元データの重複/欠損調査に価値あり）。
- **seeding 高速化の正攻法は ET ではなくスキャンカーネル経済の根本改良**（uint8 飽和加算 + 4-bit
  LUT の port5 圧削減、WS-2 analysis 参照）。本負の結果は Round-5B の方向性（量子化・カーネル根本改良）
  を支持する。

### 成果物
実装は破棄（`include/arcflare/SeedScan.hpp` / `Index.cpp` single-global 分岐 / `AF_SEED_ET` /
`test_routing_pq_kernel.cpp` 等価性テスト）。設計・論証・RED テスト構成は git 履歴（本ブランチの
本コミット前の作業ログ）と本節に記録。RED 等価性テスト（heap+ET ≡ heap-only、dense-tie 境界、
slack −2 で FAIL / +1 で PASS を確認）は correctness 論証が正しかったことの裏付けとして特記。
