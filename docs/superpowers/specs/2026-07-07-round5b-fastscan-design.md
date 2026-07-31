# Round-5B: fast-scan カーネル経済 + 量子化根本改良

**Goal:** Round-5A で定量化された本命レバー（uint8 飽和加算 + 4-bit dist-LUT、port5 −73% 見込み）で
スキャンカーネルを根本改良し、glove-100 mid（対 ScaNN 2.6-3.2x 負け = 最大の負けセル）と 1T seed scan
（seed の 65-87%）を攻める。B3 で RaBitQ/SymphonyQG 型の量子化・グラフ改良を research → 設計する。
承認: ユーザー承認済み「A→B 連続実行」(2026-07-06) の B フェーズ。

## 根拠（Round-5A 実測・分析、docs/superpowers/specs/2026-07-06-avx512-lut16-analysis.md）
- 現行 LUT16 スキャンの port5 は ~9 uop/(block·2plane)。**89% が byte→word 展開**（extract+vpmovzxbw）、
  lookup は 11%。vpermi2b では削減 0%（実証済み負の結果）。
- **uint8 飽和加算 + 4-bit dist-LUT** なら widening を全廃: LUT 値域を 4-bit (Lmax=15) に再量子化すると
  M=64 で `(M/2)·15 = 480 > 255` は 2-plane 毎 flush、または `(M/4)·15=240 ≤ 255` 粒度で uint16 昇格
  （正確な範囲設計は実装時に形式化）。port5 ~9 → ~2.4 (−73%)。**AVX2 でも同構造で効く**（vpaddusb は AVX2 に存在）。
- seeding ET の負の結果（WS-1）: seeding は emit-throughput 律速 → ET でなく **emit そのものを速くする**
  本アプローチが正攻法。
- presort undershoot（WS-1 副次）: sampled-threshold が sift recall 0.0043 を損失 — cheap fix 候補。

## Architecture

**B1: 4-bit fast-scan フィルタ + 正確 re-check（本命、AVX2 実測可）**
- 新カーネル族: dist-LUT を per-query で 4-bit に floor 量子化（**floor = 単調下界を保存 → K1 ET と同じ
  superset-filter 論証が成立**）。uint8 vpshufb lookup → **vpaddusb 飽和加算**（widening ゼロ）→ 周期的
  uint16 昇格。閾値比較で survivor 抽出 → survivor のみ既存 8-bit/float 経路で正確 re-score。
- 適用点: ①beam seeding の single-global emit（最大の獲物、seed 65-87%）②scan_tier ③（適合すれば）
  nearest_2level route。
- recall 保証: floor 量子化の下界性 + 正確 re-check → **top-k 境界はビット一致可能**（K1 と同型の論証を
  必須とする）。survivor 率が高すぎると re-score が支配 → 4-bit 分解能で十分に棄却できるかが鍵（要実測。
  ダメなら 5/6-bit も試す）。
- AVX2 実装 + AVX512BW 同型 + SDE 検証 + icelake コンパイル。ET(chunk 早期終了) との併用は B1 では
  複雑化回避のため任意（フィルタ一括→re-check の 2-pass 構造を優先）。
- 成功基準: glove 1T seed scan **−40%↑**、glove/sift/nytimes 1T QPS **+25%↑**（iso-recall、対 main
  fresh-build A/B）、recall ビット一致（re-check 論証）、80T チャンピオン回帰なし（交互×3）。

**B2: presort undershoot 修正（小、B1 と独立）**
- sampled-threshold の保守側 bias（undershoot→ゼロ方向）+ 超過分の exact trim。seed scan 律速を崩さない
  こと（追加コスト < 10µs）。成功基準: sift np48 recall +0.003↑、QPS 中立（−2% 以内）。

**B3: RaBitQ / SymphonyQG research → 設計ゲート**
- DeepResearch: RaBitQ（JL-invariant binary quantization + unbiased estimator）、SymphonyQG
  （graph+RaBitQ 統合、glove/NYTimes 公式リーダー）、Glass/NGT-QG の実装構造。ArcFlare の
  sign-tier/RPQ/graph 資産との統合可能性を評価し、**B3 設計 doc を別途起こす**（index 再構築を伴うため
  B1/B2 マージ後に着手判断）。

## Tech Stack
C++20 / AVX2 vpaddusb・AVX512BW / Intel SDE / 既存 unit suite + TDAD / flock ベンチプロトコル
（1T 中心、80T 交互×3、fresh-build A/B 厳守）

## Success Criteria（Round-5B 全体）
1. B1 成功基準達成（上記）→ glove mid 対 ScaNN gap を 2.6-3.2x → **2x 未満**へ（AVX2 実測）
2. Ice Lake 理論: port5 分析で −60%↑ を文書化 + SDE 機能検証 PASS
3. B2: sift recall +0.003↑ / QPS 中立
4. 動的更新回帰なし・全 unit PASS（AVX2 + SDE）
5. B3: 設計 doc 完成（実装は判断ゲート後）

## Scope
- In: スキャンカーネル再設計（LUT 量子化含む）、seeding/scan_tier 適用、B3 research
- Out: index フォーマット変更・グラフ構築変更（B3 設計ゲート後に判断）、公式リポジトリ PR
