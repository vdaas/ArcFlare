# CONTEXT — mission arcflare-annb-top (2026-11-03)

設計面談（/swarm-architect フル設計モード）で合意した決定事項・用語・不変条件。
提案書全文: `/tmp/claude-1000/-home-kpango-go-src-github-com-vdaas-ArcFlare/5b1d35c6-355f-42ac-843e-d3331d7ed924/swarm/proposals/2026-11-03-arcflare-annb-top-design.md`

## 決定事項

- **決定 0 — 主目標指標:** 「1 スレッド逐次クエリ QPS を、同一ワークロードのプロセス 30 個を背景で並走させて測る値」（1T+31 並走）。
  - 根拠: ann-benchmarks の非 batch 実行は各コンテナを CPU 1 個に固定し、最大 31 個を並走させる（`ann_benchmarks/main.py:43-49`）。
  - T80 と batch は副次指標とする。recall は ann-benchmarks 準拠の距離閾値（k 番目の正解距離 + 1e-3）を正とし、ID 一致 recall は併記に留める。
- **D1 — 量子化完結探索 (QCB, `beam_mode=rpq`):** 既存の coarse-RPQ-only ビーム（`Index.cpp:3956-4113`）を土台にする。
  - 探索中は、ノードごとに連続格納された隣接の RoutingPQ 4-bit codes（`SoAGraph.hpp:846-901`）による距離だけを使う。
  - exact fp16 は最終 rerank（`result_expansion × k` 件）でのみ計算する。
  - 経路は opt-in とし、index の形式は変えない。
- **D2 — グラフ:** まず既存の ONNG(out64/in120) を graft して QCB で A/B する。+10% 以上ならネイティブの reconstruct を実装する（密 kNN → 角度 prune → 次数制御）。GORDER はグラフ確定後に適用する。
- **D3 — 打ち切り:** 既存の `term_eps`（`(1+ε)·d_k`）を RPQ 距離空間に拡張し、(ε, result_expansion) の 2 パラメータで掃引する。新しい機構は作らない。
- **D4 — Jaccard:** 独立モジュール `SetIndex`。dense の `Index` は変更しない。
  - データは CSR のソート済み uint32 集合で持つ。exact は AVX2 の交差カウントで計算する。
  - ルーティングには、ノード内に連続格納した 256-bit の 1-bit MinHash を使う。exact は最終 rerank のみ。
  - グラフは NN-descent で作り、α-RNG で prune する。
  - 実装結果 (2026-11-04, merge a5a0f30): MinHash routing は A/B で負 (docs/superpowers/specs/2026-11-03-set-index-minhash-routing-negative.md) のため opt-in・既定 OFF (`sig_bits=0`、exact beam が既定)。
    追加要素: farthest-first landmark 64 点から近い 4 点を seed、長さ比の大きい交差は galloping、永続化は SETIDX02 (全体 checksum)。

- **D5 — insertBatch の backlink (2026-11-04, ユーザー決定):** insertBatch() も insert() と同じ O(1) overflow backlink (`addOverflowEdge`) を常に張る。
  - 根拠: backlink 無しでは build 後の増分 insertBatch で追加点がほぼ到達不能 (fashion-mnist +6000 点で newGT recall_annb 0.85 vs insert() 0.996)。
  - 初回 build のグラフも変わり得るため、ann-benchmarks の build 経路 (insertBatch → rebuild_brute_force) の recall/QPS 不変を計測で確認する。O(N)/batch の addBacklinksForBatch は使わない。

## 用語

- **QCB:** Quantized-Complete Beam。探索を量子化距離のみで完結させ、exact は最終 rerank のみで計算するビーム。
- **1T+31 並走:** 測定対象 1 プロセスを taskset で 1 コアに固定し、他コアで同一ワークロードを 30 プロセス並走させる測定条件。
- **champion:** 各データセット × recall 帯で、algos.yaml に昇格させる最良の構成。

## 不変条件

- 既存 champion 経路（fp16/SQ4 ビーム、scan_tier）の結果はビット一致を保つ。新しい経路は opt-in で追加する。
- 動的更新（insert/remove）の性能劣化は <5%、recall 劣化は 0。
- すべての性能主張は、flock で直列化した同一 index の A/B の数値で示す。負の結果は `docs/superpowers/specs/` に記録する。
- AVX-512 の性能値はローカルで測れないため、GitHub Actions では機能の正しさのみを権威とする。
