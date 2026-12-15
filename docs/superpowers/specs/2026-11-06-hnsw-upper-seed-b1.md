# B1: HNSW 上位層 seeding (opt-in) — 実装と結果 (2026-11-06)

base 968efb7 (CONTEXT.md D6 / B1)。commit: RED `15a3e56` → GREEN `1c98eb7`。その後の指摘修正 (rebuild() 追従、SQ4 無し config での test skip): RED + GREEN の 2 commit を追加 (git log 参照)。
sift-1M と fashion-mnist (どちらも L2、SQ4 beam)、solo 1T `taskset -c <idle core>`、`flock -x /tmp/dig5_bench.lock`、
各 run で busy cores(>50%) <= 4 を確認 (全 350 run で最大 4)、n=5 中央値、recall は `recall_annb`。
**測定は 1 台 (Zen2, AVX2) のみ。angular・他 dataset (glove / nytimes / gist 等) は未測定**。

## 結論

- 既定経路は **bit-identical** (id-dump cmp、下記)。flag は `SearchParameters::hnsw_seed` (既定 false)、bench は `--hnsw-seed=1`。
- 同一の新 index 内 A/B (グラフ同一) で、等 recall の QPS は **sift +12〜23%、fashion +9〜13%** (±5% noise を超える)。
  特に sift の recall 0.99 帯は +22%。
- 効果は recall 全帯で出た。固定 ef 比較 (sift ef=64: recall 0.9853 vs 0.9857) でも +9.3% (9302 vs 8512)。
- 採用の判断材料としては十分に大きいが、**L2 の 2 dataset のみの結果**であり、一般化はしない。

## 1. 仕様と実装

| 項目 | 内容 |
|---|---|
| 入手 | `graftHnswGraph` が hnswlib 0.8.0 saveIndex の level>=1 link / entry / maxlevel を追加で読み、ArcFlare 内部 id に写像して `setHnswUpper()` |
| 永続化 | 任意 sidecar `mt_hnsw_upper.bin` (magic `HNSU` / version 1 / N / maxlevel / entry / ノード列)。`meta_version` は上げない。無い・不正・N 不一致は warn して無視 (load は成功) |
| 探索 | flag on かつ L2 + `beam_mode=sq4` + SQ4/SQ8 store + RoutingPQ batch path のとき、centroid probe (`nearest_2level`) と cluster 走査を省き、既存 SQ4 ADC (`sq4_dist1`) で entry から level maxlevel..1 を greedy 降下、得た 1 点から level-0 beam を開始 (`Index.cpp` の `graph_entry` 直前、既存の `goto seeds_done`) |
| fallback | 上記を満たさない / section 無し: 従来 seeding + stderr に warn を **プロセスで 1 回** |
| 無効化 | `replaceGraphEdges` / `rebuildGraph*` は階層を破棄。`reorderForLocality` は id 写像で remap。`rebuild()` (tombstone compaction) は `old_to_new` (死んだ node は -1) で remap し、死んだ node とそこへの link を落とす。entry が死んだら残存 node の最高 level (同 level は最小 id) を新 entry にして maxlevel を再計算、level>=1 に生存 node が無ければ階層を clear。tombstone は降下で踏まない (entry が死んでいれば生存 upper node、それも無ければ生存 entry_points へ) |

**CONTEXT.md D6 / チーム指示との差**: 指示は「`nearest_2level` を省くのは `use_coarse_e && !use_sq8_e` のときのみ」だった。
SQ4 beam は q の SQ8 encode のため SQ8 store を必須とする (`need_sq8_q ... && hasSQ8()`) ので、SQ4 config では
`use_sq8_e` が常に真になり、その条件では機能が一度も有効にならない。そこで `use_batch` (= batch beam) 下では
residual / tier-2 ADC 状態 (`active_cid`, `q_res`, `t2_lut`, `adc_int8`) の読み手がすべて `!use_coarse` の legacy
cand_q beam と legacy seeding の側にあることを `Index.cpp` の使用箇所 (adc_dist / maybe_rebuild_adc / t2_lut / initial_cid の全参照) で確認し、
`hnsw_seed_active` のときだけそれらの構築も省いた。eligibility は `use_sq4_beam` と同値で、`assert` を置いた。
非適格 config (beam_mode=auto など) は flag on でも flag off と bit 一致することをテスト (T8d) で固定している。

## 2. 検証

| 検証 | 結果 |
|---|---|
| 実 hnswlib 0.8.0 file の byte 形式 (tests/data/hnsw_real_n400.hnsw、`gen_hnsw_real_fixture.py` で生成) | 上位層ブロックの読了 offset == file size、link は全て < cur、level-l の link は level>=l の node のみ、entry の level == maxlevel、level>=1 の割合 0.282 (≈1/M)。実形式は記憶どおりだった |
| 実 sift / fashion の hnswlib file (M=32 efc=500) | graft ログに `upper layers: maxlevel=4 (sift) / 3 (fashion)` |
| `ctest` (build: AF_SQ4=ON AF_SQ8=ON AF_FP16_BEAM=OFF、Release) | 39 test 中 38 pass、`test_qcb_regression` は **SKIP (exit 77、golden が別 build fingerprint)**。base (968efb7) の同 binary も exit 77 で同じ。FAIL 0。新規 `test_hnsw_upper` pass |
| default 経路 bit identity: id-dump (`AF_DUMP_IDS`) を 968efb7 の ann_bench と `cmp` | 12 組すべて IDENTICAL (各 400000 byte = 10000 query x k10 x 4B): fashion {新 graft index, champion index} x {np2/ef64 sq4, np8/ef256 sq4, np4/ef128 auto}、sift {新 graft index, champion index} x {np1/ef64 sq4, np2/ef128 sq4, np4/ef256 auto}。base は section 付き index も問題なく読む |
| dispatcher 確認 | 全 flag-on run で fallback warn は 0 件。`SearchStats::hnsw_seed_evals` (path を通ったときだけ非零) を使うテストで path 通過を検証。sift 実 query 1000 本 (scratch の評価ツール、非 commit) で降下の SQ4 評価数は平均 167 (最小 82 / 最大 283)。旧 cluster 走査は約 1089 eval (リード提供値) |

## 3. 測定

index 生成 (scratchpad、ann-benchmarks/indices は無変更): hnswlib M=32 efc=500 を 16 thread で build (sift 164 s、fashion 12 s)。
champion index のコピーに `graft_hnsw_graph` で再 graft。**再 graft された level-0 は champion の level-0 とは別物** (並列 build は非決定)。
そのため主比較は同一新 index の flag off vs on (グラフ同一)、副次比較は元 champion index (flag off)。
off/on の差は新旧グラフの差より大きい: 補間値では new_off と champ_off の差は sift ±0.5% / fashion ±1.2% 以内 (個別 config では最大 -4.2%、sift np1/ef28 の 13700 vs 14305)。

等 recall QPS。off 側は champion 掃引 (np/ef/ncs) と低 recall 追加行、on 側は ef 掃引のみ (np/ncs は無効)。
補間は両側の隣接 frontier 点間の log-QPS 線形補間 (推定)。実測のみは「recall>=t を満たす最良の測定点」。

| dataset | t | new_off 補間 | new_on 補間 | on/off (補間) | champ_off 補間 | on/champ_off |
|---|---|---|---|---|---|---|
| sift | 0.90 | 16316 | (on の最小 recall が 0.9143 のため補間不可) | 実測 2 点: 18968@0.9143 vs 15374@0.9153 = +23% (recall は on が 0.0010 低い) | 16327 | - |
| sift | 0.95 | 12955 | 15010 | **+15.9%** | 13019 | +15.3% |
| sift | 0.97 | 10808 | 12138 | **+12.3%** | 10749 | +12.9% |
| sift | 0.99 | 6455 | 7884 | **+22.1%** (実測: 6824@0.9941 vs 5562@0.9945 = +22.7%) | 6465 | +21.9% |
| fashion | 0.90 | 20005 | 22694 | **+13.4%** | 19946 | +13.8% |
| fashion | 0.95 | 18080 | 20377 | **+12.7%** | 18198 | +12.0% |
| fashion | 0.97 | 16949 | 19029 | **+12.3%** | 17136 | +11.0% |
| fashion | 0.99 | 14146 | 15351 | **+8.5%** | 14194 | +8.2% |

固定 ef の対応点 (sift、n=5 中央値): off np1/ef48/ncs16 = 0.9746@10367、on ef48 = 0.9740@11483 (+10.8%)。
off np1/ef64/ncs16 = 0.9857@8512、on ef64 = 0.9853@9302 (+9.3%)。
recall の run 間ばらつきは全 config で 0.0001 以下 (recall 不安定による警告 0 件)。QPS は外れ値 run があるため中央値を採用 (min/max は生データ)。

on 側の frontier (sift、recall→QPS): 0.9143→18968 / 0.9459→15577 / 0.9635→13284 / 0.9740→11483 / 0.9853→9302 / 0.9941→6824 / 0.9969→5438 / 0.9989→4008 / 0.9994→3220 / 0.9998→2295 / 0.9999→1810。
(fashion: 0.8776→23373 / 0.9301→21812 / 0.9706→18990 / 0.9904→15284 / 0.9952→12958 / 0.9981→10240 / 0.9989→8625 / 0.9995→5558 / 0.9999→3369。)

### 生データと driver (bench であって再計算コマンドではない)
`/tmp/claude-1000/-home-kpango-go-src-github-com-vdaas-ArcFlare--claude-worktrees-mission-arcflare-annb-top-20261103-110228/3f50d711-90d6-40b8-9085-6fa1c225bd3a/scratchpad/`
- `res-sift-all.jsonl` (185 run)、`res-fashion-all.jsonl` (165 run): 1 run = 1 行 (family / np / ef / core / busy / qps / recall)。
- `bench_hnswseed.py`: **bench driver** (run 間で flock + busy 確認 + 1 core pin、family を round-robin で interleave)。`analyze_hnswseed.py`: 集計。
  `build_hnsw.py`: hnswlib 再生成 (arcflare.py と違い file を削除しない)。出力 `an-*-all.txt`。
- ann_bench は recall<0.99 で exit 1 を返す (`sub_bench.hpp` 末尾) ので、driver は rc を失敗判定に使っていない。

## 4. 限界・リスク

- **L2 / SQ4 / 2 dataset のみ**。angular は `lp_ef >= max_edges` の clamp (`Index.cpp` angular 分岐) が ef 掃引を塞ぐので別課題。hnsw_seed は `!is_angular_` を要求し、angular では legacy + warn。
- 再生成した level-0 が champion と別物 (交絡) → 副次比較は参考値。新旧 off の差は補間値で sift ±0.5% / fashion ±1.2% 以内だった (上記)。
- 1 台 (1T solo) のみ。ann-benchmarks 本番の contended 並列下では未測定 (SQ4 record layout の知見では solo 利得が contended で縮む可能性がある)。
- section 追加 footprint: sift で file 3.2 MB + メモリ off[] (N x 4 B = 4 MB)。
- 初版は RPQ LUT16 構築 (`buildGlobalLUT16`) を残している (beam が RPQ block を使うか未確認で bit-safe を優先)。sub-timer 内訳 (AF_PROFILE) は今回未取得で、setup/seed/beam の µs 内訳での利得源の確定はしていない。
- Python/Rust SDK と ann-benchmarks (`arcflare.py` の fit、algos.yaml、graft 後の保存) には未配線。上位層の自前 build (D6: 効いた場合のみ) は未着手。
