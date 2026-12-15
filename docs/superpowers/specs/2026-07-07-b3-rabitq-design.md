# B3 設計 doc — RaBitQ 正統化 3 フェーズ設計（per-vector x₀ → implicit rerank → Extended RaBitQ）

**日付:** 2026-07-07 / **担当:** B3 research→design / **前提 doc:** `docs/superpowers/specs/2026-07-07-b3-rabitq-research.md`（commit 52f4064, phased GO 受理済）
**ステータス:** 設計ドラフト（**実装は全フェーズともゲート後**、下記「ゲート構造」参照）。repo は read-only、本 doc は /tmp/dig5/。

---

## 0. スコープとゲート構造（最重要）

**判定（B3 research より）:** ArcFlare は既に RaBitQ 1-bit estimator（`AsymDist.hpp` の定数 `RABITQ_SCALE=√(π/2)`）と SymphonyQG 型 co-located 隣接コード（`SoAGraph.hpp` の `rpq_blocks_`/`neighbor_codes_`）を実装済み。正統版との差は **per-vector `x₀` 欠如** と **explicit rerank** に局在するため、低〜中リスクの増分で正統化できる（phased GO）。

**ゲート構造（team-lead 訂正を反映）:**
- 本設計の **全 3 フェーズの実装着手は、B1/B2 マージ後のゲート判断（ユーザー判断）に統一する。**
- 根拠: Phase 1 は additive sidecar だが **`meta_version` bump を伴う index フォーマット変更** であり、Round-5B 設計 doc の **Out スコープ**（「index フォーマット変更・グラフ構築変更（B3 設計ゲート後に判断）」）に該当する。∴ 「B1/B2 と並行先行」は採らない。
- ゲート順: **B1/B2 マージ完了 → 本 doc レビュー → ユーザー go 判断 → Phase 1 → 実測 → Phase 2 → 実測 → Phase 3 go/no-go（rebuild 判断）。**
- 各フェーズは独立に revert 可能（sidecar additive + runtime toggle）。Phase 間に hard dependency は Phase2⊇Phase1（x₀ factor 依存）、Phase3 は独立だが Phase1/2 の実測結果を go 条件とする。

```text
[B1/B2 merged] ──gate(user)──> Phase1(x₀ unbiased + rerank gate)
                                   │ 実測(glove mid rerank↓)
                                   ▼
                                Phase2(implicit rerank on co-located)
                                   │ 実測(fp16 gather 撤去)
                                   ▼
                                Phase3 go/no-go  ──(要 full rebuild)──> Extended RaBitQ
```

**検証プロトコル（全フェーズ共通、既存継承）:** `flock -x /tmp/dig5_bench.lock`（複数プロセス禁止）、**1T 中心**、**fresh-build A/B**（対 main）、**80T は同順位交互 ×3**（thermal ±25% 対策）、competitor-data/*.json を baseline。recall は全点 A/B 記録。

---

## 1. 記法と現状カーネルの対応（数学的土台）

IVF centroid を `c`、SRHT 回転後のデータ/クエリを `x_rot, q_rot`、残差を `r_x = x_rot−c`（norm `‖r_x‖`）、`r_q = q_rot−c`（norm `‖r_q‖`）とする。unit 残差方向を `o = r_x/‖r_x‖`、`q̂ = r_q/‖r_q‖`。1-bit sign code の復元 unit codeword を `ō`（各成分 ±1/√D、`ō = P·sign(r_x)/√D` 相当）。

- **per-vector 係数:** `x₀ := ⟨ō, o⟩`（経験的に D 全域で ≈0.8、Gaussian 下で `E[x₀]=√(2/π)≈0.7979`）。
- **ArcFlare 現状（`AsymDist.hpp`）:** `adc = 2·sum_pos − q_sum = Σ_i q_int8[i]·(2·bit_i−1)`。`q_int8 = round(q̂·127)` ゆえ `adc/(127·√D) = ⟨q̂, ō⟩`。full ADC:
  ```text
  d̂_const = ‖r_q‖² + ‖r_x‖² − 2‖r_q‖‖r_x‖·RABITQ_SCALE·adc/(127·√D)
          = ‖r_q‖² + ‖r_x‖² − 2‖r_q‖‖r_x‖·(1/E[x₀])·⟨q̂,ō⟩      … (現状: 定数 √(π/2)=1/E[x₀])
  ```
- **正統 RaBitQ:**
  ```text
  d̂_x0   = ‖r_q‖² + ‖r_x‖² − 2‖r_q‖‖r_x‖·(1/x₀)·⟨q̂,ō⟩            … (per-vector 1/x₀)
  ```
  **∴ 変更は「定数 `1/E[x₀]` を per-vector `1/x₀_i` に差し替える」ことに帰着。** カーネル本体（VNNI `tier1_adc`）は不変、乗じるスカラだけが per-vector 化する。

---

## 2. Phase 1 — per-vector x₀ による unbiased estimator + error-bound rerank gate 【第一フェーズ・本命/低リスク】

### 2.1 数学的論証

#### (a) unbiased 性
`q̂` を `o` 方向と直交方向に分解: `q̂ = ⟨o,q̂⟩·o + √(1−⟨o,q̂⟩²)·e`（`e⊥o`, `‖e‖=1`）。すると
```text
⟨ō, q̂⟩ = ⟨o,q̂⟩·⟨ō,o⟩ + √(1−⟨o,q̂⟩²)·⟨ō,e⟩ = ⟨o,q̂⟩·x₀ + √(1−⟨o,q̂⟩²)·⟨ō,e⟩.
```
ランダム直交回転 `P` を全ベクトルに適用しているため、code を固定した条件下で `ō` の `o`-直交平面への射影は方向対称 → `E[⟨ō,e⟩]=0`。ゆえに
```text
E[⟨ō,q̂⟩ / x₀ | code] = ⟨o,q̂⟩      （code 固定条件付き unbiased）。
```
`⟨o,q̂⟩` を上式で置換した `d̂_x0` は真の L2 距離 `d = ‖r_q‖²+‖r_x‖²−2‖r_q‖‖r_x‖⟨o,q̂⟩` の unbiased 推定。現状の定数 `1/E[x₀]` は per-vector には biased（各ベクトルの `x₀_i` が母平均から乖離する分だけ系統誤差）。

#### (b) 誤差 bound の導出
RaBitQ 集中不等式（arXiv 2405.12497）:
```text
P{ |⟨ō,q̂⟩/x₀ − ⟨o,q̂⟩| > (√(1−x₀²)/x₀)·(ε₀/√(D−1)) } ≤ 2·exp(−c₀·ε₀²).
```
内積誤差 `δ_ip ≤ (√(1−x₀²)/x₀)·ε₀/√(D−1)`。距離は `d = …−2‖r_q‖‖r_x‖⟨o,q̂⟩` ゆえ距離誤差は
```text
|d̂_x0 − d| ≤ 2‖r_q‖‖r_x‖·δ_ip = ‖r_q‖ · [ 2‖r_x‖·√(1−x₀²)/x₀ · ε₀/√(D−1) ] =: ‖r_q‖ · Eb(x₀,‖r_x‖).
```
`Eb` は per-vector 定数（`x₀_i, ‖r_x,i‖` のみに依存）で **build 時に事前計算・保存可**（RaBitQ の `fac.error = 2·max_x1·√((‖r_x‖/x₀)²−‖r_x‖²)`、`max_x1=1.9/√(D−1)` = ε₀/√(D−1) at 選択信頼度、と一致）。

#### (c) rerank-skip の安全条件
現 top-k の第 k 位 exact 距離を `τ_k`。片側 **下界** `d_lb := d̂_x0 − ‖r_q‖·Eb`。
```text
d_lb > τ_k  ⟹  真値 d ≥ d_lb > τ_k（確率 ≥ 1−2exp(−c₀ε₀²)）⟹ この候補は top-k に入り得ない ⟹ exact rerank を skip して安全。
```
逆に `d_lb ≤ τ_k` の候補のみ survivor として fp16 exact rerank へ。→ **rerank 集合を確率保証付きで縮小**（Round-3「survivor 高で rerank 支配」に直撃）。

#### (d) bit-exact 規律との両立（重要な設計判断）
本 skip は **確率的**（K1 ET の exact superset-filter とは性質が異なる）。ArcFlare の「recall ビット一致」規律を壊さないため:
- **2 レバーに分離する:**
  - **1a（unbiased estimator, 安全）:** 定数 → per-vector `1/x₀`。rerank 集合サイズ（`reorder_n`）は不変。改善するのは *survivor の順序品質* のみ → 同 `reorder_n` で recall↑（平均的に）、または同 recall で `reorder_n`↓。correctness risk なし（rerank は従来どおり survivor 全 exact 再計算）。
  - **1b（error-bound gate, 確率的）:** `d_lb>τ_k` skip。**信頼パラメータ ε₀ を runtime knob 化**し、既定を保守側（miss 確率 < 1e-4/候補 相当、例 ε₀≈4）に。**`ε₀→∞` で gate 無効化＝1a のみ（従来と同一挙動）** を必ず用意（フォールバック＝ロールバック）。
- ∴ Phase 1 は「1a を常時 on（安全な精度改善）＋ 1b を保守 knob（速度改善、既定は控えめ）」。bit-exact が要る計測では 1b off で 1a の純効果を測る。

### 2.2 変更ファイル
| ファイル | 変更 |
|---|---|
| `include/arcflare/AsymDist.hpp` | full-ADC の scale を定数 `RABITQ_SCALE` → per-vector `inv_x0`（or 融合値 `x_over_x0=‖r_x‖/x₀`）引数化。VNNI `tier1_adc` 本体は不変。`Eb` 算出 helper 追加。 |
| `include/arcflare/AsymDistTable.hpp` | `AsymDistQueryState` に `‖r_q‖`（既存 `q_norm`）で十分。rerank gate 用 `Eb·q_norm` 計算パス追加。 |
| `include/arcflare/VectorRecord.hpp` | **不変**（38B 維持）。x₀ は別 sidecar（後方互換のため record 拡張は避ける）。 |
| `include/arcflare/SoAGraph.hpp` | `mt_rabitq_x0.bin` の save/load、`hasRabitqX0()`、`rabitqXOverX0(id)` accessor。 |
| `include/arcflare/Index.hpp` | meta/version、`hasRabitqX0()`、gate 用 SearchParameters（`rabitq_conf_eps`）。 |
| `src/Index.cpp` | build: tier1 encode 時に `x₀_i=⟨ō_i,o_i⟩` と融合値を算出・sidecar 書出（`buildMultiTier`）。load: sidecar 読込 + 欠如時 fallback。scan_tier & beam rerank: `d̂_x0` + gate 適用。`meta_version` 4→5。 |

### 2.3 データフォーマット変更
- **新規 sidecar `mt_rabitq_x0.bin`:** `[uint32 N][uint32 flags][N × fp16]`、各要素は **`x_over_x0_i = ‖r_x,i‖/x₀_i`**（query 時の除算を回避、RaBitQ の `x_x0` 慣習に一致）。別途 `Eb` 係数は `x_over_x0` と `‖r_x‖`(=既存 norm_fp16) から load 時導出。
- **`mt_meta.bin`:** `meta_version` 4→**5**、新フィールド `has_rabitq_x0`。
- **後方互換:** sidecar 欠如 or `meta_version<5` の旧 index は `x_over_x0 = ‖r_x‖·√(π/2)`（＝定数 fallback、現状挙動と bit 一致）。**旧 index を無効化しない。rebuild 不要。**

### 2.4 TDAD テスト方針
- **RED→GREEN（unbiased）:** 合成 Gaussian（D=100/128/256）で per-vector `x₀` estimator の平均誤差 `E[d̂−d]→0`、定数 scale は有意な bias を持つことを確認する unit（`test_rabitq_x0.cpp` 新規）。
- **encode round-trip:** build→sidecar→load で `x_over_x0` が fp16 精度内一致。
- **bound soundness（統計）:** 合成データで `P{|d̂−d|>‖r_q‖·Eb}` が `2exp(−c₀ε₀²)` 以下（選択 ε₀ で経験的検証、violation 率をログ）。
- **gate 等価性:** `rabitq_conf_eps→∞`（gate off）で rerank 集合・top-k が **1a-only と bit 一致**；保守 ε₀ で recall 低下 ≤ 許容（後述）を確認（`test_rerank_gate.cpp`）。
- **後方互換:** sidecar 無し index load → 定数経路 → 既存 golden 結果と bit 一致。
- **動的更新:** insert/remove 後の x₀ sidecar 整合（新規ノードの x₀ 追記、tombstone 無効化）。

### 2.5 成功基準（対象負けセルと目標値）
- **主対象 = glove-100 mid（対 ScaNN 2.6-3.2x）:** 1a で **iso-recall にて rerank 集合（`reorder_n`）−30% 以上**（scan_tier, 1T, glove/nyt）、recall 低下 ≤0.001。1b（保守 ε₀）で更に survivor −X%。**B1（4-bit fast-scan）と合算で glove mid gap を 2.6-3.2x → <2x**（Round-5B 成功基準1 の達成に寄与）。
- **全帯（横断）:** rerank コスト減による 1T QPS +（B1 と直交して積める分）。
- **回帰ガード:** 80T champion 設定（sift/fashion/glove25 sq4 beam 等）交互×3 で **regression なし**。beam 既存経路 recall（1a-only）は従来 golden と乖離 ≤0.001（unbiased で僅かに変動しうるため、bit 一致でなく tolerance 判定）。動的更新 ops/s・1% 入替 recall 劣化 main 比 <5%/0。
- **中間判定:** 1a-only で glove mid の iso-recall reorder_n が縮まなければ（filter 飽和が estimator 改善を吸収）→ 1b の寄与と Phase2 へ判断を送る。

### 2.6 ロールバック手段
- `mt_rabitq_x0.bin` は additive → **削除で完全復帰**（load が定数 fallback）。
- runtime toggle: `AF_RABITQ_X0=0`（sidecar 無視）/ `rabitq_conf_eps=∞`（gate off, 1a のみ）。
- `meta_version` fallback で旧 loader 互換。graph/rebuild と非結合。

---

## 3. Phase 2 — SymphonyQG 型 implicit re-ranking を既存 co-located block へ 【中〜大】

### 3.1 数学的論証（correctness）
SymphonyQG の核心: **ノード訪問時に自ノードの exact 距離を計算し result pool を直接 seed、隣接距離は approximate(RaBitQ) のまま traversal 順序のみを駆動、末尾の一括 fp16 rerank gather を撤去**。
- **recall 保証:** result set に admit される頂点は「visit された頂点」に限られ、visit 時に必ず exact 距離が計算される → **result pool は常に exact 距離のみで順位付け**。∴ implicit-rerank の top-k recall は **同 ef の explicit-graph-traversal（隣接も exact）の recall に等しい**（近似は探索の *到達順* を変えるのみ、admit 判定は exact）。
- 現状 ArcFlare の explicit rerank（beam 終了後に候補集合を `raw_flat_` へ random gather して fp16 再計算）に対し、implicit は gather を visit 時の逐次アクセスに融合 → **random-access 撤去**（glove/NGT の bottleneck）。
- Phase 1 の per-vector x₀（unbiased 隣接距離）と組むと traversal 誘導が正確化し、同 ef で到達品質↑。

### 3.2 変更ファイル
| ファイル | 変更 |
|---|---|
| `src/Index.cpp`（`~210, 934, 3900-3961`） | co-located sequential scoring 経路で visit 時 exact 距離を pool seed、終端 rerank gather を撤去（toggle 下）。 |
| `include/arcflare/BeamSearcher.hpp`（`~233`） | SymphonyQG beam loop に implicit-rerank モード追加。 |
| `include/arcflare/SoAGraph.hpp`（`rpq_blocks_`, `~790-854`） | （任意）per-neighbor Factor（x₀ 由来）を block layout に融合し隣接 approximate 距離を unbiased 化。または Phase1 sidecar を gather。 |

### 3.3 データフォーマット変更
- 最小案: **フォーマット変更なし**（Phase1 sidecar を隣接採点時に参照）。
- 融合案（性能上位）: `rpq_blocks_` block に per-neighbor `x_over_x0`(bf16) を追加 → `buildRoutingPQ` 拡張 + `saveRoutingPQ` hdr 拡張 + `meta_version` 検討。`rpq_blocks_`/`neighbor_codes_` は **load 後再構築**（非 serialize）ゆえ融合でも旧 index 互換は保ちやすい。

### 3.4 TDAD テスト方針
- implicit-rerank の top-k recall ≥ explicit-rerank recall（同 ef、tolerance 内）を全 dataset で（`test_implicit_rerank.cpp`）。
- random-access 計数（gather 回数）の削減を計測フックで確認。
- 動的 insert/remove 後の co-located block 再構築（`buildNeighborCodes`/`buildRoutingPQ`）整合。
- toggle off で explicit 経路と bit 一致。

### 3.5 成功基準
- **glove-100 mid / 1T:** fp16 gather 撤去で **iso-recall にて 1T QPS +Y%**（目標: glove mid の対 ScaNN 残差を Phase1+B1 と合算で <2x に、glove 1T の対 NGT 差を縮小）。
- 80T champion 交互×3 regression なし。動的更新回帰 <5%/0。

### 3.6 ロールバック
- toggle `AF_IMPLICIT_RERANK=0` で explicit 経路維持。融合案は sidecar/rebuild と非結合（load 時再構築）。

---

## 4. Phase 3 — Extended（multi-bit）RaBitQ code を scan tier / co-located block へ 【高天井・要 full rebuild・go/no-go ゲート】

### 4.1 数学的論証
Extended RaBitQ（arXiv 2409.09913）: ±1/√D binary codebook を **B-bit uniform grid** `G={−(2^B−1)/2+u}^D`（正規化+回転）に一般化。同じ unbiased estimator 形 `⟨ō,q̂⟩/x₀` を保持し、内積が **古典 scalar quantization + RaBitQ 正規化** に一致 → 既存 FastScan LUT16 ＋ B1 の uint8 飽和加算 kernel にそのまま乗る。誤差は **1 bit 追加で半減**（`ε<2^(−B)·5.75/√D`）。報告値 B=5→recall>95%(rerank 無)、B=7→>99%。利得は 2-6 bit 域が最大。

### 4.2 変更ファイル
- 新規 `include/arcflare/RabitqExtended.hpp`（B-bit encode + estimator、codebook-free grid）。`RoutingPQ.hpp` scan 統合（B1 kernel dispatch）。`src/Index.cpp` build/load。新 sidecar。

### 4.3 データフォーマット変更（高リスク）
- 新 codes sidecar（`mt_rabitq_ext_codes.bin`）+ `meta_version`→**6**。**全 index の再構築（rebuild）必須**（RoutingPQ 4-bit PQ dist-LUT を B-bit RaBitQ へ置換/併設）。動的更新の block 再構築経路も検証要。

### 4.4 TDAD テスト方針
- B-bit encode/estimator と 1-bit の連続性（B=1 で Phase1 と一致）、recall-vs-B 曲線、B1 kernel 上の SDE 機能検証、AVX2 実機 recall/QPS A/B。

### 4.5 成功基準
- **glove-100 mid:** recall-per-scanned-byte 向上で **Phase1+2+B1 と合算し gap <2x を確実化**、可能なら勝ち。B(3-4bit) の sweep で最適点確定。

### 4.6 ロールバック
- 並行 codec（旧 RoutingPQ 温存）。**go/no-go ゲート**: Phase1/2 の実測で glove gap が既に <2x に達していれば Phase3 は保留（rebuild コスト回避）。

---

## 5. 付録 — Round-5C 候補（B3 スコープ外・実装設計不要）

- **glove-100 1T: integer-radius bounded wide-fanout traversal（NGT-QG 型）.** NGT-QG の 2x 優位は quantizer でなく traversal policy に由来（ONNG graft 否定的結果と一致）。co-located block を全隣接 FastScan し、integer `explorationRadius`（k 番目 best から更新）で大半を heap 前に早期棄却する探索ループを設計すれば、高次数近傍の安価評価で glove 1T gap を攻められる。quantizer 非依存の探索経路改修。

- **sift-128 1T 0.995 帯: prefetch 深さ auto-tuner（Glass `Optimize()` 型）.** Glass の 1.3x 優位は auto-tuned two-tier prefetch（1000 query で `po`=隣接先読み数 / `pl`=code cacheline 数を grid search）に由来。ArcFlare は `prefetchRoutingPQ`/`prefetchOffset` を持つが深さは固定。build/load 時に軽量 grid search で per-dataset の prefetch 深さを較正すれば sift 1T Glass gap を縮小できる。quantizer 非依存。

---

## 6. まとめ（ゲート判断者向け）
- **第一フェーズ = Phase 1（per-vector x₀）**: 数学的に unbiased・後方互換 additive sidecar・rebuild 不要・全帯 rerank 減。1a（安全な精度改善）＋1b（保守 knob の rerank skip）に分離し bit-exact 規律を保つ。
- **全実装は B1/B2 マージ後のユーザーゲート判断に統一**（Phase1 の meta_version bump も Round-5B Out スコープに該当するため）。
- Phase 2（implicit rerank, gather 撤去）→ Phase 3（Extended RaBitQ, 要 rebuild・go/no-go）と段階化。各段独立 revert 可。
- 検証は既存プロトコル（flock・1T 中心・fresh-build A/B・80T 交互×3）継承。
- glove 1T / sift 1T の残 gap は quantizer 非依存の別レバー（Round-5C 候補、付録）。
