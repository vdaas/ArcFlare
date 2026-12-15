# Round-5C 実測結果 — prefetch 深さ auto-tuner（opt-in infra として採用）

**日付:** 2026-07-09 / **担当:** c5-prefetch (5c-prefetch-autotune) / **機:** AMD Threadripper 3990X (AVX2, no AVX512)
**設計 doc:** `2026-07-08-5c-prefetch-tuner-design.md`（承認済み）

**結論（先出し）:**
- **prefetch tuner は「回帰不可能な opt-in infra」として完成・採用**。default OFF で main と
  **byte 同値**（sift 1T で 5C-default ≈ main、実測 +1.4% = ノイズ帯）。per-query override /
  mutable tune member / `MIN_GAIN`+stability gate が設計通り動作、**index フォーマット非変更**。
- **本機 TR 3990X では prefetch 深さ tuning の効果は marginal**。sift 1T 0.995 帯で最良 po=16 が
  **+3.2%（対 main 中央値）**、ノイズ帯（±3%）に埋没。`--tune` の stability gate は sift で
  「不安定 → default 据え置き」、glove/nyt で「gain 無し → default 据え置き」を機械判定。
- **成功基準（設計 §5）: 1 未達・2/3/4 達成**。sift +10〜20% は本機で未達だが、glove/nyt 回帰なし・
  80T 回帰なし・全 unit PASS は達成。B1 と違い wired 時も **回帰なし（負ではなく中立）**。
- **真の判定は Ice Lake 実機（ann-benchmarks 公式環境）でのみ可能**。本機で Ice Lake は SDE 機能
  エミュレーションのみで**タイミング計測不可**。対 Glass 1.3x gap の回収可否は falsify されておらず、
  公式環境で `--tune` を実行して初めて確定する。

---

## 1. 実装（3 commit、worktree feat/5c-prefetch-autotune）

- `d6e75f8` tuner core: `PrefetchTune`/`PrefetchTuneOptions`/`PrefetchTuneResult`（SearchContext.hpp）、
  `SearchParameters` per-query override（`beam_pfah`/`seed_pfah`/`sq8_pfah`/`sq2_pfah`/`scan_pf_dist`/
  `beam_pl`、既存 `sq4_pfah` の一般化）、`af_resolve_pfah()` 3段フォールバック resolver
  （優先順位 `params.*` > `prefetch_tune_.*`(active時) > constexpr 既定）。`mutable PrefetchTune
  prefetch_tune_`（Index.hpp、既存 `mutable` 先例に倣う）。`optimizePrefetch()`（coordinate descent、
  median-of-R measure、stability_runs 一致判定）、`selectPrefetchDepth()`（clock 非依存の純選択コア:
  argmax + `MIN_GAIN` gate + `(po小,pl小)` 辞書順 tie-break）。§1.2/1.3 の 12+2 prefetch 経路の
  `constexpr` を resolver 呼び出しに置換（hot loop の構造・分岐不変）。
- `100e359` `cmd/sub_bench.hpp` `--tune`: WARMUP を較正に転用。先頭 min(1000,nq) test query で
  `optimizePrefetch` を単スレッド較正 → 選定 cfg を mutable member に採用 → 本計測。`[Tune]` 計装出力。
  **flag-safe arg parsing**: `--` flag を positional 解析前に argv から圧縮除去（`--tune` を positional
  中間に置くと `adaptive_probe_ratio` の `std::stof("--tune")` が throw していたクラッシュを修正）。
- `4de91f2` 強制深さ flag `--beam-pfah=N`/`--seed-pfah=N`/`--beam-pl=N`（同一 binary で po sweep =
  プラットフォーム別較正の計測ツール）+ median/列挙順/安定性の決定性 doc-comment。

**clamp（UB 回避）:** 全 prefetch 使用箇所で配列 index が `< fp_cnt`/`< *_cnt`/`< N` でガードされてから
access、かつ prefetch lambda 内でアドレス計算前に `id < N && (size_t)id*Draw+Draw <= raw_flat_.size()`
を再チェック。過大 po（テストで 1000）でも末尾越えポインタ演算は発生しない。

---

## 2. テスト（AVX2 native + SDE icelake-server、全 PASS）

`tests/test_prefetch_tune.cpp`:
1. **正しさ不変（prefetch=hint）**: 同一 index・query で、ランダム po/pl **100 通り**（pool に
   0=default / 1=最小 / 64・128・1000=過大 を含む）× 60 query を `PrefetchTune` member 経路と
   `SearchParameters` per-query 経路の**両方**で走らせ、全て reference（active=false）と top-k の
   (id, distance, routing_distance) **ビット完全一致**。加えて params>tune 優先順位・境界（過大 po）検証。
2. **決定性**: `selectPrefetchDepth()` を固定 QPS 表で検証（mock-timer 等価 — cfg* 決定ロジックは
   clock 非依存の純関数に集約）。argmax / tie→小 depth / `MIN_GAIN` 未達→default / 縮退入力→default。
3. **optimize 後不変**: `optimizePrefetch()` 実行後も出力が reference とビット一致。

---

## 3. 実測（TR 3990X native AVX2、flock 下 per-run 分割、recall 全点記録）

### 3.1 sift-128 1T iso-recall A/B（champion M64-K256-a1.50-ep32-cs128-gorder-l2, ef=512 crinn=off, 交互×3, 1 thread）

recall: **全 12 run で 0.9967 完全一致**（prefetch=hint の不変性を実測でも確認）。

| config | round1 | round2 | round3 | 中央値 | 対 M |
|---|---|---|---|---|---|
| M (main default) | 541 | 564 | 566 | 564 | — |
| D (5C default)   | 541 | 574 | 572 | 572 | +1.4% |
| P8 (po=8)        | 586 | 568 | 565 | 568 | +0.7% |
| P16 (po=16)      | 579 | 588 | 582 | 582 | **+3.2%** |

- **D vs M = +1.4%（±3% ノイズ帯 → constexpr→変数 refactor は回帰なし）。**
- **[code review Critical 充足] reviewer 要求「constexpr→const 化による default-OFF 経路の codegen 劣化を A/B で検証（sift 1T/80T、±5% 以内）」は本節の M(main-default) vs D(5C-default) 比較で充足: 1T 564 vs 572（+1.4%）、80T 4204 vs 4235（+0.7%、§3.2）— いずれも ±5% 以内のノイズ帯で、3段フォールバック resolver 化による default 経路の劣化は検出されない。**
- po=16 が hardcode 36 よりわずかに速いが、集計法（中央値/平均）で ±数% 揺れるノイズ帯。**+10〜20% には遠い。**

### 3.2 sift-128 80T champion（同 config, threads=80, 交互×3）

recall: 全 0.9967 一致。

| config | round1 | round2 | round3 | 中央値 |
|---|---|---|---|---|
| M (main default) | 4204 | 4200 | 4205 | 4204 |
| D (5C default)   | 4258 | 4235 | 4213 | 4235 |
| P8 (po=8)        | 4212 | 4181 | 4238 | 4212 |

- 全て ±1.3%。**80T 回帰なし**。po=8 の gain も無し（帯域律速で prefetch 深さは効かない、想定通り）。

### 3.3 glove-100 / nytimes-256 --tune 回帰（1T fp16, 1000 cal query, R3 stability3）

| dataset | baseline recall/QPS | --tune 後 recall/QPS | tuner 判定 |
|---|---|---|---|
| glove-100  | 0.7516 / 197 | 0.7516 / 197 | 全軸 default（stable=1, active=0） |
| nytimes-256| 0.9482 / 234 | 0.9482 / 237(noise) | 全軸 default（stable=1, active=0） |

- `MIN_GAIN` gate が「gain 無し=触らない」を正しく判定。**両 dataset 回帰なし**（構造的担保を実証）。

### 3.4 sift-128 1T `--tune` 較正 生値（ef=512 crinn=off, 参考）

```text
 run1: seed_pfah→0(def16)  beam_pfah→8  qps 559→581 (+3.9%, gate クリア)
 run2: seed_pfah→0(def16)  beam_pfah→8  qps 552→575 (+4.2%, gate クリア)
 run3: seed_pfah→0(def16)  beam_pfah→0  qps 568→568 (+0.0%, 未クリア)
 → unstable across stability_runs → keeping defaults（active=0）
```
- beam_pfah=8 が方向一致 signal を出すが 3回目で gate 未達 → stability gate が不安定と判定し default に
  フォールバック（設計 §3 の thermal/contention robustness が正しく発火）。

---

## 4. 成功基準（設計 §5）判定

| # | 基準 | 判定 | 根拠 |
|---|---|---|---|
| 1 | sift 1T +10〜20% iso-recall | **未達** | 本機で最良 po=16 が +3.2%（ノイズ帯） |
| 2 | glove/nyt 回帰なし | **達成** | `--tune` が default 据え置き（3.3） |
| 3 | 80T 回帰なし | **達成** | ±1.3%（3.2） |
| 4 | 全 unit PASS（AVX2 + SDE icelake） | **達成** | §2 |

---

## 5. honest な結論と Ice Lake 制約

- **hardcode `PFAH`=36 は本機ではやや深い**（po=16 が僅かに速い）**が、adopt に値する安定 gain は無い**。
  tuner はこの判断を `MIN_GAIN`+stability gate で**機械的に実行**（sift=不安定で棄却、glove/nyt=gain 無しで棄却）。
- 効かない理由は B1 と同族: fp16 beam の random gather でも本機では **load-latency-hiding の余地が小さい**
  （B1 が packed scan で確定した load-latency bound と整合）。
- **Ice Lake 制約（重要）:** 成功基準は target = ann-benchmarks 公式環境（AWS Ice Lake, AVX512/VNNI,
  1T 非バッチ）で測る QPS だが、本機で Ice Lake は **SDE 機能エミュレーションのみ**で cycle/timing を
  再現しない → **SDE はタイミング計測に使えない**。∴ 対 Glass 1.3x gap の回収可否は本機では**確定不能**。
  prefetch の最適 po/pl はプラットフォーム依存（DRAM latency / compute 比が異なる）ゆえ、**公式 Ice Lake
  run では `--tune` の使用を推奨** — 本 infra はまさにその用途のために存在する。
- **測定窓延長を見送った理由:** (b) 強制深さ A/B で実効 gain がノイズ帯（+3% 前後）を超えなかったため、
  R/stability を増やして gate を通す試みは費用対効果が低い。窓を広げても marginal な採用にしかならず、
  **本機固有の po 値を焼き込むリスク**（Ice Lake で逆効果になり得る）の方が大きい。tuner を per-環境
  実行させる方が正しい。

**成果物の位置づけ:** default OFF で出荷リスクゼロ、opt-in の機能＋テスト付き（デッドコード非該当）、
強制深さ flag は将来のプラットフォーム別 sweep の計測ツール。B1（負の結果、統合 revert）と異なり、
本 infra は **中立（回帰なし）＋ 将来の公式環境較正用ツールとして採用**。

---

## 6. 一次ソース / 参照
- 設計: `2026-07-08-5c-prefetch-tuner-design.md`
- load-latency bound: `2026-07-08-b1-negative-result.md` §2
- 実装: SearchContext.hpp（`PrefetchTune`/`af_resolve_pfah`）、Index.cpp（`optimizePrefetch`/
  `selectPrefetchDepth`、12 経路）、ScanTier.cpp（2 経路）、cmd/sub_bench.hpp（`--tune`/強制 flag）、
  tests/test_prefetch_tune.cpp。
- 計測ログ: `/tmp/dig5c_ab_sift.log`（1T）、`/tmp/dig5c_ab_sift_80t.log`（80T）、
  `/tmp/dig5c_tune_regress.log`（glove/nyt）、`/tmp/dig5c_tune_sift.log`（sift 較正生値）。
