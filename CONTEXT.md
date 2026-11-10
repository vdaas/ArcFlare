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

- **D6 — 探索経路の再設計 (案 B, 2026-11-06, ユーザー決定):** glass 型の新探索経路を opt-in で段階投入する (B1 seeding → B3 fp16 参照の最終 rerank 集約 → B2 record 1 line 化 + 先読み)。既定経路は不変。
  - 根拠: sift champion 77 µs/q = setup 9.4 + seed 12.3 + beam 52.0 + rerank 3.0。beam は line あたり時間が glass より 27% 悪く MLP が約半分 (scratchpad/miss/miss-diag.md)。小改善の積み上げ (案 A) では最良競合比 0.58〜0.77 の差が埋まらない見込み。
  - B1 上位層の入手: まず hnswlib 保存ファイルの level≥1 を graft して利得を実測し、効いた場合のみ ArcFlare 自前の上位層 build を作る。
  - B1 seeding: flag on では centroid probe と cluster 走査を丸ごと省き、上位層の greedy 降下で得た入口 1 点から beam を始める (完全置換、併用はしない)。
  - B1 降下の距離: 既存 SQ4 record の ADC 距離 (新しい保存領域を作らない)。
  - B1 永続化: index dir の任意の追加セクション。無い index は従来どおり load でき、flag on でも旧 seeding に戻って警告を 1 回出す。本体形式の version は変えない。

  - B1 実装結果 (2026-11-06, merge f2ff93c): `--hnsw-seed` / `SearchParameters::hnsw_seed`、sidecar `mt_hnsw_upper.bin`。同一 index on/off 等 recall QPS sift +12.3〜22.1%、fashion +8.5〜13.4% (solo 1T)。適用は L2 + SQ4 batch beam のみ。
  - B2 (2026-11-06, ユーザー決定): 段階 1 = 新経路に 1〜2 hop 先の SQ4 record 先読み (rec2r 型、miss-diag 実測 solo +9.6% / contended +1.0%)。段階 2 = per-vector meta を持たない global-scale SQ4 (64B = 1 line/eval、glass SQ4U 型) を opt-in 試作し、等 recall QPS で採否を決める。
    - meta を別配列に分ける案は不採用: SQ4 距離は評価ごとに meta (max/norm/min/inv15, `Index.hpp:667`) を読むため 2 line のままで、T-sq4-layout (同置で solo +26%) の後退になる。
    - 段階 1 結果 (merge f837e07, T-pf2hop): は既定 off の opt-in `SearchParameters::pf2hop`。sift solo 等 recall +12.1〜17.2%、contended は全 ef で min-max が重なり有意差なし。
    - 段階 2 (T-sq4u) の設計 (2026-11-06, 計画 + Fable 計画レビュー): 量子化は per-dim offset `lo_d` + global step `s`、query は半 step 整数 `qq` (±112 clamp)、距離 `(s/2)²(Σqq²+4·Σc(c−qq))` を同じ 64B code から計算 (per-vector meta 不要)。1 line/eval になるのは `d_eff_ ≤ 128` (sift) のみで、fashion (d_eff_=1024) は退行なし確認だけに使う。store は `AF_INDEX_PER_NODE_STORES` に登録 (rebuild/reorder/insert に自動追従、専用 `sq4u_stride_`)、`buildMultiTier()` 再実行で失効させる。任意 sidecar `mt_sq4u.bin`、load 時自動 build なし。探索は `hnsw_seed_active` 必須の独立 block (既定経路不変)。
    - 段階 2 の採否条件 (2026-11-06, ユーザー決定, 測定前に固定):
      - solo 1T: 4 帯 (recall 0.90/0.95/0.97/0.99) 中 3 帯以上で等 recall QPS +7% 以上。主比較は pf2hop on 同士 (`hs_pf2` vs `hs_u_pf2`)。
      - contended (`--contend=30`): +5% 必須。測り方は対にした測定 — solo sweep から帯ごとに recall が一致する ef 対 (ef_cur(b), ef_u(b)) を決め、contended でその対を同一 core・交互に帯ごと 10 対 (計 40 対) 走らせ、対ごとの QPS 比を取る。合格 = 40 対 pool の比の中央値 ≥ 1.05 かつ各帯の中央値 ≥ 1.00。比較は pf2hop off 同士 (`hs` vs `hs_u`)。測定前に pf2hop の既存 raw を off-vs-off に割って同ルールの偶然合格率を較正する。
      - kill: G0 = sift 標本で recall@64 が現行 SQ4 比 0.01 超悪化 (data のみ / data+query 丸めの 2 系統で原因切り分け)、G1 = kernel micro (先読み付き) 1.25× 未満。
    - 段階 2 結果 (merge 2e2f887, T-sq4u): 採否条件を両方満たし採用 (opt-in `--sq4u=1`、既定 off、sidecar `mt_sq4u.bin` v4)。sift solo 等 recall hs_u_pf2/hs_pf2 = 1.396/1.360/1.327/1.269、contended 40 対 pooled median 1.6875 (帯 1.68/1.71/1.72/1.33)、fashion solo 1.12〜1.13 (退行なし)。contended の背景負荷は各 arm と同じ workload (ann-benchmarks `--parallelism` 同型)。angular・AVX-512 は未測定。
  - B3 (2026-11-07, ユーザー決定, 計画 scratchpad/plan-b3.md): hs_u 経路では fp16 exact が visit ごとに先読みなしで 1 本ずつ計算され (Index.cpp:3336-3337)、末尾の gather は no-op。B3 = 「集約」= implicit を落とし SQ4U 近似の上位 R 件を fp16 8 本バッチで 1 パス rerank (全 line 先読み)。spec/test 名は `d6b3-*` (2026-07 の B3 Phase1/2 と区別)。
    - 進め方: Step 0 (lib 無変更、bench に --rerank-factor/--rerank-n を追加) で上限 F=(T1−T0n)/T1 を測る → G0 通過なら案2 (集約) を主、案1 (先読みのみ、bit 一致) を対照。案3 (sq4u 下の setup 削減) は G1 (dead setup ≥3%) 通過時のみ別タスク。
    - kill: G0 = F<8% が 4 帯中 3 帯以上 → 案1/2 中止。G0' = T0R の等 recall 包絡が T1 比で全帯 ≤+2% → 案2 中止。
    - 採用: solo sift 1T hs_u_pf2 vs hs_u_pf2+d6b3 で 4 帯中 3 帯以上 等 recall QPS +5%。contended は段階 2 と同じ対測定 40 対、pooled median ≥1.03 かつ各帯 ≥1.00 (測定前に偶然合格率を較正)。fashion は退行確認のみ。
    - 全 line 先読みは新フラグ下のみ (既定経路は timing も不変)。R は {16,32,48,64,96} を ef と掃引し、等 recall 包絡で帯ごとに (ef,R) を固定。
    - Step 0 結果 (merge 927b673, spec 2026-11-07-d6b3-step0.md): F 10.4/11.6/11.6/13.5% (G0 通過)、等 recall 包絡 +4.2/5.1/5.5/8.1% (G0' 通過)、dead setup 0.5〜1.7% (G1 → 案3 なし)。利得の主因は sq4u 経路で implicit off (T0g、同 ef 同 recall で +3.9〜5.9%)。
    - 案2 の形 (2026-11-07, ユーザー決定): 設定だけ・軽量版ではなく、計画どおり sq4u 経路専用の集約処理を新フラグで実装する (implicit を落とす、SQ4U 近似の上位 R 件、fp16 8 本バッチ、全 line 先読み、専用テスト一式)。採用条件は上記のまま。比較対象は hs_u_pf2 (T1) とし、T0g/T0R (既存設定のみ) も対照として併記する。
    - 案2 測定結果 (2026-11-10, branch swarm/t-d6b3-agg-20261106-193744, spec 2026-11-08-d6b3-agg-meas.md): Checker PASS。solo FAIL (1.046/1.045/1.048/1.071、≥1.05 は 1/4)、contended FAIL (pooled 0.9815、帯 0.973/0.960/0.954/1.053)、fashion PASS (+1.3〜3.5%)。全 line 先読みは solo で −0.3〜0.5%。flag off の A/A は noinline 化後 −0.4〜0.6% (未解明)。
    - 案2 の扱い (2026-11-10, ユーザー決定): 採否の前に、contended で低 ef 帯が負になる原因を調べる調査タスクを入れる (B3 継続、未 merge)。
    - contended 調査 (2026-11-10, spec 2026-11-10-d6b3-agg-contended.md): 低 ef 劣化は再現せず (fresh 20 対/帯: 0.997/1.001/1.005、A/A null pooled 0.9999)。0.99 帯 (ef 128) は contended +6.5% (2 回とも利得)。規則上は pooled 1.0074 で FAIL のまま。
    - 案2 の結論 (2026-11-11, ユーザー決定): **不採用**。事前固定の採用条件 (solo 1/4、contended pooled <1.03) を満たさないため。mission branch には spec と raw のみ取り込み、ライブラリ・bench のコードは branch `swarm/t-d6b3-agg-20261106-193744` (HEAD 48fd89a) に残す。0.99 帯の利得 (solo +7.1%、contended +6.5%) は champion 再調整時の再検討候補として記録するのみ。B3 は終了。

## 用語

- **QCB:** Quantized-Complete Beam。探索を量子化距離のみで完結させ、exact は最終 rerank のみで計算するビーム。
- **1T+31 並走:** 測定対象 1 プロセスを taskset で 1 コアに固定し、他コアで同一ワークロードを 30 プロセス並走させる測定条件。
- **champion:** 各データセット × recall 帯で、algos.yaml に昇格させる最良の構成。

## 不変条件

- 既存 champion 経路（fp16/SQ4 ビーム、scan_tier）の結果はビット一致を保つ。新しい経路は opt-in で追加する。
- 動的更新（insert/remove）の性能劣化は <5%、recall 劣化は 0。
- すべての性能主張は、flock で直列化した同一 index の A/B の数値で示す。負の結果は `docs/superpowers/specs/` に記録する。
- AVX-512 の性能値はローカルで測れないため、GitHub Actions では機能の正しさのみを権威とする。
