# ArcFlare World-#1 Tuning Design (2026-07-02)

**Goal:** ann-benchmarks 全データセット・全 Recall 帯で世界 1 位。動的更新対応を維持しつつ、AVX2（ローカル Zen2）と AVX512（公式 r6i.16xlarge Ice Lake）の両方で最速。

**Key Insight (Phase 1):** 公式 ann-benchmarks は単一 CPU 非バッチ実行（parallelism=31 は実験の並列化であり、各アルゴリズムは 1 CPU）。これまでのチューニングは 80T バッチ中心 → **1T 非バッチ Pareto の確立と最適化が最大ギャップ**。

**Architecture — 4 Work Streams:**

- **WS1: 1T 非バッチ Pareto 確立とチューニング（最優先）**
  全 6 データセット（sift/glove-100/glove-25/nytimes/gist/fashion）で n_threads=1 の recall-QPS カーブを測定し、公開リーダー水準（CRINN/SymphonyQG/Glass/NGT-QG）と比較。1T ではキャッシュ・プリフェッチ挙動が 80T と異なるため operating point（np/ef/ncs/psm/crinn/srg/fgf）を再探索。
- **WS2: AVX512 完全性検証**
  `-DARCFLARE_MARCH=icelake-server` で全 SDK バリアントのコンパイル検証。hot path カーネル（gpq4_batch_ip_4block、asym SQ4 系、fp16 8x batch、insert8）の AVX512 実装網羅を監査。Intel SDE 導入可能なら機能一致テスト。
- **WS3: 動的更新の検証・強化**
  insert/insertBatch/remove/rebuild の機能テスト。更新後 recall 維持の測定。劣化が大きければ IP-DiskANN (arXiv:2502.13826) 型の局所 in-place 修復を導入。
- **WS4: 2026 研究適用**
  SymphonyQG (arXiv:2411.12229) 型の隣接コード co-location + FastScan layout の spike。効果確認後に本実装。SAQ (2509.12086) / Extended RaBitQ (2405.12497) はインデックス再構築を伴うため余力次第。

**Tech Stack:** C++20 (clang 21) + nanobind SDK + ann-benchmarks (vdaas fork)。

**Success Criteria:**
1. 各データセット recall≈0.9/0.95/0.99 の 1T QPS が公開リーダー水準を超える（少なくともローカル AVX2 での相対比較で Glass/hnswlib ローカル実測超え）
2. icelake-server ビルドが全バリアントでコンパイル成功（+SDE があれば機能一致）
3. insert 5% + remove 5% 後の recall 劣化 < 1%（rebuild で完全回復）
4. 既存 80T バッチ性能に回帰なし

**Scope:** ArcFlare worktree feat/all-dataset-tuning（C++ カーネル・Index）+ ann-benchmarks algos.yaml / arcflare.py。

**Non-Goal:** 新規データセット（deep-image/lastfm）のダウンロードは帯域・時間次第の任意項目。

**承認メモ:** ユーザー指示「チューニングを最後まで続けて世界1位になるようにしてください」により自律完走モード。設計承認ゲートは本ドキュメント記録をもって通過扱い。
