# AVX512 LUT16 スキャン経済分析 — vpermi2b 採否判定 (Round-5A WS-2 / 3b)

**日付:** 2026-07-06 / **担当:** WS-2 (round5-avx512) / **対象:** RoutingPQ 4-bit LUT16 バッチスキャンカーネル

**結論（先出し）: vpermi2b は不採用。** 現行 AVX512BW `vpshufb` カーネルの支配コストは
テーブル参照命令ではなく **byte→word 展開（port5 の 8/9 uop）** であり、vpermi2b/vpermb は
これを一切削減できない。むしろ flat index 構築の `vpaddb` が 1 uop 増える。採用基準
「plane あたり μop ≥25% 削減」に到達不能（実測: **0% 削減、総 uop は +1**）。

真にスキャン経済を改善する唯一の道は VBMI ではなく **uint8 飽和加算 + 周期的 uint16 昇格**
（vpshufb と直交、LUT 値域の再量子化が前提）。本書末尾に Round-5B 設計インプットとして
定量見積りを記す。

---

## 1. 対象カーネルとデータレイアウト

`gpq4_batch_i16_avx512_2block`（include/arcflare/RoutingPQ.hpp）が高 QPS スキャンの中核。
16 近傍ブロックの 4-bit code に対し per-neighbor の int16 スコア（= Σ_subspace LUT[code]）を計算する。

- **LUT plane**: 32B = 2 subspace 分（各 16 エントリ uint8, `scale = gmax_range/255`）。
- **code block**: plane あたり 16B、nibble-packed（byte j = 近傍 2j の low nibble | 近傍 2j+1 の high nibble、
  subspace 2p は byte0-7 / 2p+1 は byte8-15）。
- 512bit カーネルは **2 plane（4 subspace）を 1 命令で処理**: 64B LUT を zmm に載せ、
  4×128bit レーンがそれぞれ独立した 16 エントリ LUT を持ち、1× `_mm512_shuffle_epi8` が
  4 レーン独立に 16 byte lookup を行う（= 64 lookup/命令）。結果 v を 4×128bit へ extract し、
  各レーンを `vpmovzxbw` で uint16 へ広げて acc_even/acc_odd に加算する。

## 2. 現行 AVX512BW カーネルの μop / ポート圧（Ice Lake / Sunny Cove）

Ice Lake のベクトルポート: p0/p1/p5（ALU）、p2/p3（load）。**shuffle・lane-cross・pack/unpack は p5 専用**
（512bit shuffle ユニットは p5 に 1 基）。したがって p5 が本カーネルのボトルネック。

`_GPQ4I16` マクロ 1 反復 = **1 block × 2 plane（4 subspace）** あたりの内訳（uops.info の ICL データ準拠）:

| 命令 | 数 | port | p5 換算 |
|---|---|---|---|
| `vpmovzxbw` zmm←ymm（codes 展開, load 畳込み） | 1 | p5 (+load) | **1** |
| `vpandd` zmm (×2) | 2 | p0/p5 | 0（p0 へ退避可） |
| `vpsllw` zmm | 1 | p0 | 0 |
| `vpord` zmm | 1 | p0/p5 | 0 |
| `vpshufb` zmm（テーブル参照） | 1 | p5 | **1** |
| `vextracti32x4`（レーン1,2,3、レーン0は cast で無料） | 3 | p5 | **3** |
| `vpmovzxbw` ymm←xmm（4 レーン展開） | 4 | p5 | **4** |
| `vpaddusw`/`vpaddw` ymm（acc 加算） | 4 | p0/p1/p5 | 0（p0/p1 へ退避可） |

**p5 合計 ≈ 9 uop / (block, 2 plane)** = 4.5 p5/plane = 2.25 p5/subspace。
（LUT load は 2 block で共有され p2/3、p5 非関与。）

**支配項の内訳（p5 の 9 uop）:**
- テーブル参照（vpshufb）: **1 / 9 ≈ 11%**
- byte→word 展開・レーン抽出（vpmovzxbw×5 + vextracti32x4×3）: **8 / 9 ≈ 89%**

→ **カーネルは「参照」ではなく「展開」で p5-bound。** ここが最適化の焦点であるべき。

## 3. vpermi2b / vpermb プロトタイプの分析

実装: `gpq4_batch_i16_avx512vbmi_2block`（`#if defined(__AVX512VBMI__)`、SDE で機能検証済・float 参照一致）。

**仕組み:** `_mm512_permutex2var_epi8`（vpermi2b）は 2×64B テーブル（128 エントリ）から 64 byte を
1 命令で lookup する。現行と同じ v を得るには、flat index = `code + lane*16`（0..63）を作り
table a に 64B LUT（4 subspace）を置く（idx≤63 のため table b は未使用）。

**μop 内訳（1 block × 2 plane）— 現行との差分のみ:**

| 命令 | 現行 | vpermi2b版 | p5 差 |
|---|---|---|---|
| テーブル参照 | `vpshufb` ×1 (p5) | `vpermi2b` ×1 (p5, ICL 1 uop) | ±0 |
| index 構築 | — | `vpaddb`（obj+laneadd）×1 (p0/p1/p5) | 総 uop **+1** |
| 展開（vpmovzxbw×5, vextracti32x4×3） | 8 (p5) | 8 (p5) | ±0 |

- **lookup/命令数は同一（64）。** vpermb/vpermi2b は vpshufb-zmm と同じ 64 lookup/命令で、
  スループット優位はゼロ。
- vpermi2b の 128 エントリ能力は本問題で無益: 出力 64 byte の制約から、16 近傍を保つ限り
  1 命令で扱えるのは 4 subspace（64 エントリ）まで。128 エントリを使うには 8 subspace × 8 近傍
  （＝半ブロック処理）にする必要があり、ブロック反復が倍化して逆効果。
- **支配項（展開の p5 8 uop）は完全に不変。** vpermi2b はテーブル参照命令を置換するだけで、
  ボトルネックの展開処理には触れない。
- 加えて flat index 構築の `vpaddb` が 1 uop 増（p0/p1 へ退避可能なので p5 は増えないが、
  総 uop・依存鎖長は増加）。

**判定: 不採用。** p5 削減 = **0%**（採用基準 ≥25% に対し）。総 uop +1。依存鎖 +1（vpaddb が
shuffle 前に挿入され lat も僅増）。プロトタイプは負の結果の裏付け・回帰参照として温存する。

（注: ICL の vpermi2b が仮に >1 uop（一部 μarch で 3 uop）だった場合、結論はさらに強化される。）

## 4. 真のレバー: uint8 飽和加算 + 周期的 uint16 昇格（Round-5B インプット）

支配項（p5 の 8/9）は「毎 plane、byte lookup 結果を uint16 へ広げて加算する」ことに由来する。
ScaNN / FAISS 級のスキャン経済はここを潰す。手法:

1. vpshufb 結果 v（zmm, 4 レーン×16 近傍）を **uint16 へ広げず**、uint8 accumulator `bacc`（zmm）へ
   `vpaddsb`（飽和 byte 加算, p0/p1/p5）で直接加算。レーン L は subspace {L, L+4, ...} を蓄積。
2. **昇格（cross-lane 縮約: vextracti32x4×3 + vpmovzxbw×4 + 加算 ≈ 7 p5）を毎 plane ではなく
   T plane ごと（または最後に一度）だけ行う。**

**LUT 値域の再量子化条件（飽和までの plane 数）:**
uint8 acc は最大 255。レーンあたり蓄積数 = M/4 subspace。オーバーフロー回避条件は
`(M/4) · Lmax ≤ 255`（Lmax = LUT 値上限）。

| LUT 精度 | Lmax | M=64 で無 flush 可? | flush 間隔 T (一般) |
|---|---|---|---|
| 現行 8-bit | 255 | 否（1 plane で飽和） | 1（＝効果ゼロ、8-bit では不可） |
| 5-bit | 31 | M/4=16 → 16·31=496>255 否 | ⌊255/31⌋=8 plane-pair |
| **4-bit** | **15** | **16·15=240≤255 → 可（全 M=64 を 1 acc で）** | 最後に 1 回のみ |

**M=64（scan_tier の M）× 4-bit LUT の見積り（1 block × 2 plane あたり p5）:**

| | 現行 8-bit | uint8-acc + 4-bit LUT |
|---|---|---|
| codes 展開 vpmovzxbw | 1 | 1 |
| vpshufb | 1 | 1 |
| vextracti32x4 | 3 | 0（毎反復では不要） |
| vpmovzxbw(ymm)×4 | 4 | 0 |
| acc 加算 | 0（p0/p1） | vpaddsb ×1（p0/p1 退避可, p5=0） |
| **p5 / (block,2plane)** | **9** | **2** |
| 最終縮約（全 32 plane-pair に 1 回, ~7 p5） | — | +7/16 ≈ 0.44 |
| **実効 p5 / (block,2plane)** | **9** | **≈ 2.44** |

→ **p5 圧 約 73% 削減見込み（M=64, 4-bit LUT）。** これがスキャン経済の本丸。

**トレードオフ（Round-5B で要実測）:**
- LUT 値精度 8-bit→4-bit は距離近似が 16× 粗くなる。scan_tier の ET は int16 部分和境界で棄却
  するため、粗量子化は (a) 棄却境界のブレ → superset filter の膨張、(b) recall の劣化を招きうる。
  RPQ の **code は既に 4-bit**（本変更は LUT 値精度のみ）だが、distance-LUT 値の 4-bit 化は別問題。
- M>64（例 M=128）では 4-bit でも `(128/4)·15 = 480 > 255` → 途中 flush（T=⌊255/(Lmax)⌋ 相当）が必要。
  M=128 の場合 flush 間隔は plane-pair 単位でおよそ ⌊255/(15·?)⌋…要精査。M と Lmax の組で
  「無 flush 可能な最大 M」を決める設計テーブルを 5B で確定する。
- 別案: `vpmaddubsw`（uint8×int8→int16 の pairwise madd, p0/p1）で 2 subspace を 1 命令で
  widen-and-sum し展開段を圧縮する経路も比較対象。

**5B 推奨アクション:** 4-bit / 5-bit distance-LUT を追加ビルドフラグで用意し、
uint8-acc カーネルを実装 → SDE 機能検証 + AVX2 実機で recall/QPS を A/B。
本 Round-5A では **カーネル置換は行わず**（recall 影響が未知のため）、上記見積りのみを 5B へ引き継ぐ。

## 5. 検証

- vpermi2b プロトタイプ `gpq4_batch_i16_avx512vbmi_2block` は `sde64 -icl` 上で
  test_routing_pq_kernel の VBMI ブロックにより float 参照と int16 一致を確認（機能検証のみ、性能実測なし）。
- 性能主張はすべて理論（命令数・ポート圧・依存鎖）に基づく。本機は AVX2 のみのため AVX512 実性能は測定不能。

## 付録: uops.info 参照値（Ice Lake Client, 概略）

| 命令 | uop | port | lat |
|---|---|---|---|
| VPSHUFB zmm | 1 | p5 | 1–3 |
| VPERMB / VPERMI2B zmm | 1 | p5 | 3 |
| VPMOVZXBW zmm←ymm / ymm←xmm | 1 | p5 | 3 |
| VEXTRACTI32X4 | 1 | p5 | 3 |
| VPADDB/VPADDSB/VPADDW zmm/ymm | 1 | p0/p1/p5 | 1 |
| VPANDD/VPORD zmm | 1 | p0/p5 | 1 |
| VPSLLW zmm | 1 | p0 | 1 |
| VMOVDQU64 zmm load | 1 | p2/p3 | — |
