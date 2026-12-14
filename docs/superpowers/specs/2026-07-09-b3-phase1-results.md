# B3 Phase 1 実装結果 — per-vector RaBitQ x₀ (1a) + error-bound rerank gate (1b)

<!-- doctest: skip-file recorded one-off command from a since-deleted scratch worktree (b3-phase1-x0) -->

**日付:** 2026-07-09 / **担当:** b3-phase1-x0 / **branch:** feat/b3-phase1-x0 (base main@13ede64)
**設計 doc:** `2026-07-07-b3-rabitq-design.md` §0-2（承認済）/ **研究 doc:** `2026-07-07-b3-rabitq-research.md` §1/§5(a)
**commit:** de7b34e (build-side x0 + 1a) → b67fdc2 (1b gate + tests) → d1c975f (code-review fixes)

---

## 0. サマリ

- **1a（unbiased estimator, 常時 on・安全）**: tier-1 full-ADC の定数 scale √(π/2)=1/E[x₀] を per-vector `x_over_x0 = ‖r_x‖/x₀`（x₀=⟨ō,o⟩ の閉形式 √D·‖res‖₂²/‖res‖₁）に置換。additive sidecar `mt_rabitq_x0.bin`（meta_version 5）。sidecar 欠如／旧 index は定数経路に bit-identical fallback（rebuild 不要）。
- **1b（error-bound rerank gate）— 実測で負・配線 revert 確定**: fp16 exact rerank の前段に「tier-1 ADC 推定 d̂_x0 + 片側下界 Eb による skip gate」（`d_lb=d̂_x0−‖r_q‖·Eb(ε₀)>τ_k` なら skip）を挿入。**NYTimes-256 SQ4 1T iso-recall で rerank_n −73〜81%（recall 低下 ≤0.0002）→ 再解釈成功基準「−30%」大幅達成。しかし QPS −14〜−20%（悪化）**。centroid_id 二段化（team-lead 承認 (a)）でも worst-case 中立未達（544→452 QPS, −17%）。**根本: tier-1 ADC 推定の支配項（query 残差 q_rot−centroid）が O(D) で fp16 exact L2 と同オーダー ⇒ 推定は本質的に安価でなく、多 centroid pool で amortize 不可。適用位置（post-beam rerank）の誤りであって機構の誤りではない**。→ **team-lead 裁定: 1b gate 配線・`rabitq_conf_eps` knob・test (d) は revert（デッドパス）**。commit a37e42e で削除。実装参照は git 履歴 b67fdc2/d1c975f/8b180bf。
- **成果 disposition**: **1a 採用（既定 on）**、**Eb 数学（AsymDist.hpp）+ テスト (a)(b)(c) 温存**（Phase 2 が traversal 内で再利用する資産）、**1b gate 配線 revert**。
- **全 unit テスト PASS（AVX2）**。revert 後の最終形も PASS。1a は全 champion beam で adc_dist 非経路の実効 no-op ゆえ **構造上 bit-identical・回帰なし**。

## 1. 「1a が fp16 経路に効かない」経緯（設計判断の記録）

前任②報告・team-lead 承認済の重要な発見: **fp16 beam mode では adc_dist が scoring に呼ばれない**（beam は各隣接を fp16 exact L2 で直接採点し、adc_dist（tier-1 推定）は使わない）。∴ 1a（adc_dist の scale を per-vector 化）は fp16 config では安全な **no-op**。性能レバーは 1b = fp16 exact rerank の削減に局在する。成功基準 §2.5 は「beam の fp16 rerank **対象数**を glove/nyt 1T iso-recall で −30%↑」と再解釈済（team-lead 承認）。

実装上、この機序はさらに具体化された: **fp16 / SQ4 / SQ2 coarse beam では tier-1 ADC query state（`adc.q_int8` / `ctx.adc_int8` / `adc_meta`）が setup 段階でスキップされる**（`!use_coarse_e || use_sq8_e` ガード）。1b gate が coarse beam で adc_dist を呼ぶ初のコードパスであるため、gate 内で ADC state を遅延初期化する（未対応だと `ctx.adc_int8` 未確保で OOB write → ASan で検出・修正済）。

## 2. 実装詳細

### 2.1 変更ファイル
| ファイル | 変更 |
|---|---|
（★=最終形で保持 / ✗=1b として revert 済 commit a37e42e）
| ファイル | 変更 |
|---|---|
| ★`include/arcflare/AsymDist.hpp` | `rabitq_x_over_x0(res,D)`（閉形式 x_over_x0、L1≈0 縮退→0）、`rabitq_error_bound(x_over_x0,norm_x,ε₀,D)`（disc<0 clamp）。Eb は Phase 2 用資産として温存。 |
| ★`include/arcflare/Index.hpp` | `has_rabitq_x0_` / `rabitq_x0_` メンバ、`hasRabitqX0()`（public）。 |
| ✗`include/arcflare/SearchContext.hpp` | `SearchParameters::rabitq_conf_eps`（1b knob）→ **revert**。 |
| `src/Index.cpp` | ★1a: adc_dist の scale per-vector 化（`AF_RABITQ_X0=0` rollback）。★buildMultiTier: x_over_x0 算出（fp16 round-trip）＋ sidecar save/load（meta_version 4→5、後方互換 fallback）。★encodeNewNodeMultiTier: 新規ノード x₀ 追記。✗1b gate（final rerank else-branch・ADC 遅延初期化・二段化）＋ SearchProfiler rr_total/rr_skip → **revert**。 |
| ✗`cmd/sub_bench.hpp` | `AF_RABITQ_CONF_EPS` env 配線 → **revert**。 |

### 2.2 数学的健全性
- 下界: `|d̂_x0 − d| ≤ ‖r_q‖·Eb`（RaBitQ 集中不等式 arXiv 2405.12497, 確率 ≥ 1−2e^(−c₀ε₀²)）。∴ `d ≥ d_lb`。`d_lb > τ_k ⟹ d > τ_k ⟹ top-k に入り得ない`。真の top-k は `d_lb ≤ d ≤ τ_k` ゆえ **決して skip されない**（+ bootstrap で最初の k_out を必ず exact 計算）→ `final_results ≥ min(k_out, nr)` 保証。
- gate off（ε₀<0）は従来の rerank 経路をそのまま通り **bit-identical**（ロールバック）。

### 2.3 テスト
**★温存 `tests/test_rabitq_x0.cpp`（1a + Eb 数学）**:
- **(a) unbiased**（回帰 slope）: |slope−1| x0=0.04-0.05 vs 定数 0.41-0.45。
- **(b) fp16 round-trip + 不変式** norm_x≤x_over_x0≤√D·norm_x + 縮退。
- **(c) bound soundness**: 片側 viol 率 0.00007-0.00015 ≪ allow 0.037（ε₀=4）。← Phase 2 が再利用する Eb の健全性検証。

**✗revert 済 `tests/test_rabitq_gate.cpp`（1b、commit a37e42e で削除）** — 実装当時の検証記録として残す:
- **(d) gate 等価**: ε₀→∞ で top-k mismatch 0/60・max|Δdist|=1.9e-6（gate-off と bit 一致）。ε₀=4 で recall 不変。gate 経路 ASan クリーンも確認済。
- **(e) 後方互換**: sidecar 削除 reload → `hasRabitqX0()`=false・定数経路 fallback。
- **(f) 動的**: remove-60 後も tombstone leak=0。
- 全 PASS（AVX2）。gate 経路 ASan クリーン。

## 3. 実測（glove-100 / nytimes-256, 1T, SQ4 beam, fresh-build with x₀）

**プロトコル**: 私有 index コピー（`/tmp/b3_bench/*`, champion aqindex から multitier を x₀ 付きで再生成）、同一 config で `AF_RABITQ_CONF_EPS` off(−1) vs on(ε₀)、`flock -x /tmp/dig5_bench.lock`（QPS 実測のみ）、bench 引数は inline 展開。rerank skip% は AF_PROFILE ビルドの `[AF_RABITQ_GATE]` 計装から（timing 歪みのため skip 率のみ採用）。

**gate 発火の確認（team-lead 要件）**: AF_PROFILE 計装で SQ4 config が gate 経路（final rerank else 分岐）を実際に通過し発火することを数値確認。gate_evaluated=`rr_total` / gate_skipped=`rr_skip` / rerank_n(after)=`reranked`。champion config は `rerank_factor` 未設定（=0）だが **SQ4 beam は `use_fp16_beam=false` ゆえ else 分岐に入る**ため gate は発火する（1a が fp16 で no-op だった同型リスクを数値で排除）。

### NYTimes-256 (angular), SQ4 beam, 1T, k=10, np=32 ncs=128 crinn=60（iso-recall A/B）
| config | recall OFF | recall ON(ε₀=3) | Δrecall | QPS OFF | QPS ON | ΔQPS |
|---|---|---|---|---|---|---|
| ef=100 | 0.8784 | 0.8783 | −0.0001 | 726 | 645 | **−11.2%** |
| ef=160 | 0.8832 | 0.8830 | −0.0002 | 547 | 440 | **−19.6%** |

rerank count（AF_PROFILE, ef=120, ε₀=3, timed-loop 集計）: `rerank_total=15,516,625 → skipped=11,360,005 (73.2%) → reranked=4,156,620`。recall=0.8798（profile ビルド）。

### 判定（混合結果 — honest）
- ✅ **再解釈成功基準「rerank_n −30%（iso-recall, recall低下≤0.001）」は達成**: **−73.2%**（≫30%）、recall 低下 ≤0.0002（≪0.001）。gate は数学的に健全・recall-safe・大量の rerank を正しく削減。
- ❌ **QPS には転嫁せず、むしろ 11-20% 悪化**（NEGATIVE result）。**根本原因**: 1b の「安価な tier-1 ADC 推定 d̂_x0」は、SQ4 rerank pool の候補が多数の centroid にまたがるため候補ごとに `maybe_rebuild_adc`（query 残差 = q_rot−centroid[cid] の再計算 D=256 + int8 encode）を誘発し、これが skip した fp16 exact L2（D=256, 512B, 8-way SIMD batch）の節約を上回る。加えて gated 経路は scalar（else 分岐の 8-way batch を失う）。∴ 「tier-1 ADC は fp16 より安い」という 1b の前提が **D=256 / 多 centroid の rerank pool では成立しない**。
- **合成 SQ4 beam（参考, D=128 N=4000 rf=8, single-centroid 寄り）**: rerank 42.5% skip、そこでは QPS 影響軽微だった（centroid 局所性が高い合成データでは残差再計算が cache hit）。実データの多 centroid 分散が QPS 悪化の分岐点。

### 改善試行: centroid_id 二段化 gate（team-lead 承認 (a)・タイムボックス）
根本原因（`maybe_rebuild_adc` thrash）への直接対策として gate を二段化:
- **Phase A（bootstrap, ADC なし）**: best-approx の k_out を fp16 exact で先に採点し τ_k を確立。
- **Phase B（gated）**: 残りを **centroid_id でソート**して処理 → 残差 rebuild が候補ごとでなく centroid ごと 1 回に amortize。
skip 安全性は順序非依存（d_lb>τ_k_current ⇒ d>τ_k_current≥τ_k_final、true top-k は不 skip）。test (d) の bit 一致・recall を再検証し維持を確認。

**再 bench（NYTimes worst-case ef=160, iso-recall A/B）**:
| config | recall | QPS | vs OFF |
|---|---|---|---|
| gate-OFF | 0.8832 | 544 | — |
| gate-ON ε₀=3 | 0.8829 | 452 | **−16.9%** |
| gate-ON ε₀=2 | 0.8819 | 468 | −14.0% |

skip 率 80.8%（さらに上昇）。単段 440→二段 452 QPS（+2.7% の微改善）だが **中立に届かず**（team-lead 判定規則「worst-case で中立未達なら即クローズ」に該当）。centroid ソートが効き切らない理由: rerank pool が nytimes K=256 の多数 centroid に分散し unique centroid 数が多い → 「候補ごと→centroid ごと」の amortize でも残差再計算総量が依然大きい。加えて tail 収集（cid 取得の getRecordConstView）とソートのオーバヘッド。**本質: tier-1 ADC 推定の支配項 = query 残差 q_rot−centroid が O(D)、fp16 exact L2 も O(D) ゆえ推定は exact より本質的に安価でない**（pool が centroid 局所でない限り amortize 不可）。

### 最終判定（1b disposition 材料 — team-lead 向け）
- **1a: 採用推奨**（安全・unbiased・後方互換 bit-identical・回帰なし。fp16/SQ4/SQ8 champion beam では adc_dist 非経路ゆえ実効 no-op だが、正統 estimator の土台・sidecar 資産として価値）。
- **1b: 本機・本経路（post-beam rerank）では負**（rerank_n −73〜81% 達成も QPS −14〜20%）。off-by-default knob として温存 or 配線 revert は team-lead 判断。
- **(i) glove D=100 の傾向見解**: D=100 は残差再計算も fp16 L2 も D=256 の ~0.4x だが **両者とも O(D) ゆえコスト比はほぼ dim 非依存** → glove でも QPS 悪化の公算大（悪化幅はやや小の可能性）。centroid 局所性も K=256 で同様に分散 → 傾向は変わらない見込み。長時間 glove build に見合う新情報は薄い（near-certain negative）。
- **(ii) Phase 2 が 1b 機構を再利用するか**: **する価値あり**。Phase 2（SymphonyQG 型 implicit rerank）はノード visit 時に exact を計算し pool を seed する＝**beam traversal 中に query 残差が既に load/amortize されている**。∴ 1b の **Eb 下界による skip 判定（数学）は Phase 2 の traversal 内枝刈りで安価に再利用可能**。1b が負だったのは「機構」でなく「post-beam rerank という適用位置」— 残差再計算が amortize されない場所だったこと。Phase 2 で正しい位置に置けば effective になり得る。

### 80T 回帰（構造論証）
revert 後の最終形は 1a のみ。1a は全 champion beam（fp16/SQ4/SQ8 = coarse or fp16 経路）で adc_dist 非経路ゆえ実効 no-op ⇒ champion search path は**構造上 bit-identical・回帰なし**。

**80T 実走確認（NYTimes-256 SQ4, 80 threads, nyt2 私有 index, 交互×3）**: 同一バイナリで `AF_RABITQ_X0=1`（1a on）vs `=0`（1a 導入前と byte-identical な定数経路）を isolate（cross-binary の compiler 差交絡なし・base 非依存）:
| round | X0=1 recall/QPS | X0=0 recall/QPS |
|---|---|---|
| 1 | 0.8800 / 14227 | 0.8800 / 13646 |
| 2 | 0.8800 / 13692 | 0.8800 / 13685 |
| 3 | 0.8800 / 13783 | 0.8800 / 13720 |

**recall 全 6 回 0.8800 完全一致・QPS 差はサーマルノイズ内（X0=1 平均 13901 vs X0=0 平均 13684、+1.6%＝1a がむしろ微速・round1 は cold outlier）→ 80T 回帰なしを実証**。構造論証（champion 経路で adc_dist 不実行）を裏付け。SDE(icelake) でも test_rabitq_x0 / test_asym_dist PASS。

## 3.5 Phase 2 への設計指示（team-lead 要件）

**1b の失敗は「機構」でなく「適用位置」**。Eb 下界 skip 判定を **traversal 内**（SymphonyQG 型 implicit rerank で node visit 時に exact 距離を計算する箇所）に配線せよ。そこでは:
- query 残差 `q_rot−centroid[cid]` が beam の ADC 採点で**既に load/amortize 済み**（rerank pool のような centroid 分散再計算が起きない）。
- ∴ `d_lb = d̂_x0 − ‖r_q‖·Eb(ε₀) > τ_k` による近傍枝刈りが**安価に成立**し得る。
- 数学は `AsymDist.hpp` の `rabitq_x_over_x0` / `rabitq_error_bound` で検証済（テスト (c) が bound soundness を統計検証、viol 率 ≤1.5e-4 ≪ 2e^(−c₀ε₀²)）。
- **post-beam rerank への再配線は禁**（本 doc で falsify 済のデッドパス）。

## 4. 既存バグ発見（B3 無関係・スコープ外 / task #4）

`buildMultiTier()` 後に `insert()` を呼ぶと `encodeNewNodeMultiTier()` の `set_centroid_id`（Index.cpp:793 付近）が `vrec_flat_` を **heap-buffer-overflow write**。原因は `SoAGraph::reserveVrecords()`（buildMultiTier 内, SoAGraph.hpp:516）が VectorRecord store を **N 件ぴったり**確保し、insert 時に per-node 拡張されないため。本 B3 実装（x₀ 追記）とは**独立**（x₀ 追記を無効化しても再現）。

**team-lead 裁定**: task #4 として登録・**本ブランチでは修正しない**（Index.cpp の conflict 回避、Phase 1 マージ後に別トラックで修正）。

**ASan 最小再現手順**（AVX2, g++ — clang は libclang_rt.asan 欠如で link 不可）:
```bash
cd .claude/worktrees/b3-phase1-x0
g++ -std=c++20 -O1 -g -march=native -fsanitize=address -fno-omit-frame-pointer -fopenmp \
    -Iinclude -Itests src/Index.cpp src/ScanTier.cpp tests/test_rabitq_gate.cpp -o /tmp/asan_b3
# insert() を buildMultiTier 済み index に対して 2 回以上呼ぶと 2 回目で発火:
#   AddressSanitizer: heap-buffer-overflow WRITE (size 4)
#   #1 VectorRecordView::set_centroid_id (VectorRecord.hpp:155)
#   #2 ArcFlareIndex::encodeNewNodeMultiTier (Index.cpp:793)
#   #3 ArcFlareIndex::insert (Index.cpp:410)
#   allocated: SoAGraph::reserveVrecords (SoAGraph.hpp:516) ← buildMultiTier (Index.cpp:5323)
```
検証時の一時 env `AF_DISABLE_X0_APPEND=1`（x₀ 追記を bypass）でも同一 overflow が発火することを確認済 → 本実装と独立の証左（1 回目の insert 後に heap メタデータが破壊され 2 回目で顕在化）。

**(f) を remove 経路のみにした判断**: 上記により insert-after-buildMultiTier は現状クラッシュするため、動的テスト(f) は安全な `remove()`（tombstone、メモリ拡張なし）のみを検証対象とした。`encodeNewNodeMultiTier` の x₀ 追記コードは隣接 SoA 配列（routing-PQ/SQ8/global-PQ）と全く同じ per-node 拡張パターンで、vrec バグ修正後に自動的に有効化される不変条件維持コードとして保持（team-lead 承認済）。

## 5. ロールバック
- **1a のみ（最終形）**: `mt_rabitq_x0.bin` 削除で完全復帰（load が定数 fallback）。`AF_RABITQ_X0=0` で sidecar 無視（定数経路 bit-identical）。meta_version fallback で旧 loader 互換。graph/rebuild と非結合。
- 1b は commit a37e42e で配線 revert 済（gate コードは残らない — 参照は git 履歴）。
