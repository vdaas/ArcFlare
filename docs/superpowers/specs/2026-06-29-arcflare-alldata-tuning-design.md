**Goal:** ArcFlare を全データセット・全Recallレベルで最速最高性能エンジンへチューニング

**Architecture:**
- 既存 K=1024 Angular インデックス (NYTimes M=96 alpha=1.4, GloVe M=96 alpha=1.4) のパラメータスイープ拡張
- Alpha=1.5 K=1024 インデックス新規ビルド (NYTimes/GloVe)
- GIST-960 SQ4 の sq4_pfah パラメータスイープ追加

**Tech Stack:** Python ベンチスクリプト + C++ Index.cpp (sq4_pfah 既公開)

**Success Criteria:**
- NYTimes K=1024: recall >= 0.985 の operating point 確認
- GloVe K=1024: recall >= 0.985 の operating point 確認 (現在 K=256 の 0.9819 を超える)
- GIST-960: sq4_pfah 最適値発見 (現状 32 デフォルト)
- Alpha=1.5 K=1024 インデックス: alpha=1.4 より低い np/ef で同等 recall 実現

**Scope:**
- /tmp/arcflare_bench_single_v2.py: パラメータ拡張 + alpha=1.5 config追加 + sq4_pfah対応
- /tmp/run_bench_seq.sh: 新 dataset 追加
- 新規インデックス: arcflare-D256-M96-K1024-a1.50 および arcflare-D100-M96-K1024-a1.50

**Key Findings (Phase 1 analysis):**
- NYTimes K=1024 recall が 0.9775 で止まっているのはスイープ不足 (np max=256)。np=512 で 0.985+ 見込み
- GloVe K=1024 recall=0.9714 は np=192 (全クラスタの 18.75% のみ probe)。np=384 で大幅改善見込み
- sq4_pfah は Python API に既公開 (arcflare_binding.cpp:289)。デフォルト 32 は D=960 に対してサブ最適の可能性
- SEED_PFAH 最適化は Fashion-MNIST に対し効果が小さい (<5%) ため対象外
