# Round-5C 設計 doc — prefetch 深さ auto-tuner（Glass `Optimize()` 相当の po/pl grid search）

<!-- doctest: skip-file design pseudo-code (struct sketch, not a compilable unit) -->

**日付:** 2026-07-08 / **担当:** Round-5C prefetch-tuner design / **前提 doc:**
`docs/superpowers/specs/2026-07-07-b3-rabitq-research.md` §4（Glass SQ8U+refine+auto-tuned two-tier prefetch）・§5、
`docs/superpowers/specs/2026-07-08-b1-negative-result.md`（seeding scan = load-latency bound の確定）、
`docs/superpowers/specs/2026-07-07-round5b-fastscan-design.md`（ベンチプロトコル）。
**ステータス:** 設計ドラフト（**実装はゲート後**）。repo は read-only、本 doc は /tmp/dig5/。
**対象:** sift-128 1T 0.995 帯 対 Glass 1.3x gap（本命）。副次: glove-100 / nytimes-256 1T。

---

## 0. スコープとゲート構造（最重要）

**判定（B3 research §4 / §5(d) より）:** sift 1T 0.995 帯の Glass 1.3x gap は **quantizer でなく engineering**（Glass の 6 機構: quantized-first traversal / **prefetch auto-tune** / integer VNNI / flat-aligned graph / bitset visited / LinearPool）。ArcFlare は既に `prefetchRoutingPQ`/`prefetchOffset` 等の SW prefetch を **固定深さで** 持つが、Glass 型の **prefetch 深さ auto-tuner（`Optimize()` の `po`/`pl` grid search）が無い**。本 Round-5C はこの 1 レバーのみを扱う（RaBitQ 非依存、B1/B2/B3 と直交）。

**本設計を「低リスク」に保つ 3 原則（最優先）:**
1. **index フォーマット変更ゼロ** — tuned 値は **メモリ内 `mutable` メンバ**にのみ保持。`meta_version` bump・sidecar 必須化は一切しない。任意 advisory ファイル（`*.prefetch.json`）は「あれば読む・無ければ default」の純オプション（B3 doc §0 の Out スコープ「index フォーマット変更」に抵触しない）。
2. **正しさ不変** — prefetch は `__builtin_prefetch`（hint のみ、アーキ的に結果に影響しない）。tuned/untuned/深さ=0 で recall・結果ビット完全一致（§4 でテスト化）。
3. **完全ロールバック** — tuner 無効時（`Optimize()` 未呼び出し）は現行の固定 `constexpr` 深さと **同一実行パス・同一定数**。既定 OFF。

**ゲート:** B1(negative)/B2(採用) は round5b でマージ済。本 doc は B3 と独立レバーゆえ **B3 ゲートに従属しない**が、着手はユーザー go 判断後。フォーマット非変更ゆえリスクは B3 Phase1 より低い。

**検証プロトコル（既存継承）:** `flock -x /tmp/dig5_bench.lock`、**1T 中心**、**fresh-build A/B**（対 main）、**80T 同順位交互 ×3**（thermal ±25% 対策）、`cmd/sub_bench.hpp` の HDF5 test 集合 + `competitor-data/*.json` baseline。recall は全点 A/B 記録。

---

## 1. 現行 prefetch 部位の棚卸し（ファイル:行・現状固定値）

`__builtin_prefetch(addr, rw=0, locality)` の locality（0=非temporal 〜 3=全レベル保持）と、**po 相当（何ノード先）** / **pl 相当（1 ベクトルあたり何 cacheline 発行）** を分けて記録する。

### 1.1 SoAGraph.hpp（prefetch プリミティブ群）

| 関数 | 行 | 発行 cacheline 数（pl 相当） | locality | 対象 | 備考 |
|---|---|---|---|---|---|
| `prefetchPackedNode` | 494–501 | **5 固定**（320B PackedGraphNode 全体） | 1 | rec+nbrs co-located | 「1–2 ノード先で呼べ」とコメント（po は呼び出し側） |
| `prefetchRecord` | 527–529 | 1（vrec_stride_ 先頭のみ） | 3 | VectorRecord | |
| `prefetchNeighbors` | 531–533 | 1（edge_ids 先頭のみ） | 2 | 隣接 ID | |
| `prefetchNeighborsFull` | 537–544 | **4 固定**（256B=M64 隣接 ID 全体） | 2 | 隣接 ID 全域 | 「HW prefetcher は random に効かないので全 line 明示」とコメント |
| `prefetchOffset` | 546–548 | 1 | 3 | offsets_[id] | |
| `prefetchRoutingPQ` | 668–672 | **可変**（`for c=p;c<e;c+=64`＝該当ノードの全 rpq block 分） | 2 | rpq_blocks_ | node ごとに block 数が変わる → pl は node 依存で既に動的 |

### 1.2 src/Index.cpp（beam / seeding / rerank 経路の固定 po/pl）

| 経路 | 行 | 定数（po 相当） | pl（cacheline/vec）| locality | 備考・sift 1T 関連度 |
|---|---|---|---|---|---|
| angular 後段 expand | 214 | `PREFETCH_AHEAD = 8` | raw_flat 1 発行 | 1 | angular のみ |
| **beam seeding fp16 rescore** | 2358–2418 | `SEED_PFAH = 16` | `n_cl_s = ⌈Draw·2/64⌉`（全 line, sift=4） | 1 | **random gather（seed id 散在）→ tuner 有効域**。16 prime → 8/4 バッチで advance |
| **fp16 beam neighbor scoring** | 2856–2867 | `PFAH = 36`, `CL = 32` | `n_cl = ⌈Draw·2/64⌉`（全 line） | 1 | **★sift-128 1T の主経路。tuner 第一標的。** コメント「~900cyc DRAM / 25cyc compute」 |
| RPQ pre-filter block 先読み | 2905–2906 | 残 block 全部 | — | 1 | brpqk 経路 |
| RPQ pre-filter cand prefetch | 2995–2996 | `RPQ_PFAH = 4` | prefetch_vec 経由 | 1 | brpqk 経路 |
| SQ8 beam | 3279–3288 | `SQ8_PFAH = 20` | `⌈sq8_dim_align_/64⌉`（全 line） | 1 | sq8 beam |
| **SQ4 beam** | 3339–3346 | `params.sq4_pfah>0 ? : 32` | `⌈sq4_stride_/64⌉` + meta | 1 | **★既に tunable（先例）。default 32、SearchContext.hpp:292** |
| SQ2 beam | 3477–3486 | `SQ2_PFAH = 48` | `⌈…/64⌉`（全 line） | 1 | sq2 beam |
| fp16 non-batch beam | 3811–3819 | `PFAH = 8` | `⌈Draw·2/64⌉` | 1 | d_eff<128 経路 |
| co-located sign_mag scan | 3838–3839, 3923–3926 | 残 block 全部 / `PFAH = 8` | wstride 単位 1 | 0 / 1 | SymphonyQG 型逐次 |
| record-based 隣接 scan | 3940–3949 | `PFDIST = 8` | prefetchRecord 経由 | 3 | 汎用 fallback |
| SQ8 rerank | 4135–4141 | `SQ8_RR_PF = 6` | sq8_codes 1 発行 | 1 | rerank_sq8 |
| fp32/fp16 exact rerank | 4215–4229 | `RERANK_PF = 8`（+8 lookahead） | raw_flat 1 発行 | 1 | 最終 rerank |

### 1.3 src/ScanTier.cpp（scan_reorder partition 経路）

| 経路 | 行 | 定数（po 相当） | pl | locality | 備考 |
|---|---|---|---|---|---|
| **partition block scan** | 342, 379–428 | `PF_DIST = 12` | 2 発行（block 先頭 + `+512`） | 1 | **連続 block（HW prefetch 効く）→ B1 が load-latency bound を確定した領域** |
| survivor fp16 rerank | 484–504 | `SEED_PFAH = 16` | `⌈Draw·2/64⌉`（全 line） | 1 | random gather（survivor id 散在）→ tuner 有効域 |

### 1.4 build 経路（Round-5C スコープ外・記録のみ）

`KMeansCentering.hpp:322,364`（`PFAH = 24`）, `:540`（`MEMBER_PFAH = 4`）は index 構築時のみ。search QPS に無関係 → **対象外**。

### 1.5 棚卸しの要点

- **固定 po（node-ahead）**が 12 種、値は 4〜48 に散らばり、各々コメントで「DRAM latency / compute の比から手決め」した経緯（例 2856: 900cyc/25cyc≒36）。**プラットフォーム（本機=TR 3990X AVX2、対象 Ice Lake AVX512）で最適点が異なる**にもかかわらず全部ハードコード。
- **pl（cacheline/vec）は全経路で「全 line 発行」に固定**（`for cl < n_cl`）。Glass の `pl`（部分 line 先読み＋HW prefetch に尾を任せる）に相当する自由度が未活用。
- **既存 tunable 先例 = `sq4_pfah`**（SearchContext.hpp:289–292, Index.cpp:3339, python binding にも露出）。**「prefetch 深さを per-query param で外出し・default は現行定数」という設計は既に前例があり、フォーマット非変更で機能することが実証済み。** 5C はこれを全経路へ一般化 + auto-tuner を足すだけ。

---

## 2. tuner 設計

### 2.1 Glass `po`/`pl` → ArcFlare パラメータ対応

| Glass | 意味 | ArcFlare 対応 | grid 範囲（推奨） |
|---|---|---|---|
| **po** | 隣接を何個先まで先読みするか | `*_PFAH`（node-ahead 深さ）: seeding=`SEED_PFAH`, fp16beam=`PFAH`, SQ8/4/2, scan=`PF_DIST` | **{8,12,16,24,32,36,48}**（現行値を包含。sq4_pfah コメントの「16–48 sweep」を全経路へ）|
| **pl** | code を何 cacheline 先読みするか | 各経路の内側 `for cl < n_cl` 発行数（現行=全 line 固定） | **{full, ⌈n_cl/2⌉, 2, 1}**（部分先読み → 尾を HW prefetcher に委譲）|

**設計判断:** po を **第一標的**（random gather 経路で latency hiding 効果が大きい）、pl を **第二標的**（prefetch 命令発行圧・prefetch buffer 占有の削減; full が最適な経路も多いので慎重に）。locality hint（第3引数）は **tuning 対象外**（現行の 0/1/2/3 を固定; 探索空間爆発と回帰リスク回避）。

**tuning 対象経路の優先度（sift 1T 0.995 帯基準）:**
1. **fp16 beam `PFAH`（Index.cpp:2857）** ← sift-128 の支配経路。最重要。
2. **beam seeding `SEED_PFAH`（Index.cpp:2360）** ← seed の fp16 rescore(random gather)。
3. SQ8/SQ4/SQ2 beam（glove/nyt が SQ 経路を使う場合）。
4. scan_tier `PF_DIST` / `SEED_PFAH`（scan_reorder 使用時）。

### 2.2 較正の実行タイミング（3 案のトレードオフ）

| 案 | 長所 | 短所 | 判定 |
|---|---|---|---|
| A. load 時 auto | 透過・Glass と同型（load 後 Optimize 自動） | load 遅延増、query 分布未知（DB sample で代用） | 既定は OFF、opt-in flag |
| **B. 明示 `Optimize(queries, k)` API** | 呼び出し側が query・タイミング制御、決定的、bench WARMUP に自然に乗る | 呼ばないと default（=現行）のまま | **推奨（主）** |
| C. online 初回 N query | ゼロ設定で自己調整 | 初回 N query が計測ノイズ源・per-query 分岐で hot loop 汚染・非決定 | 不採用（hot path 複雑化） |

**推奨 = B（明示 API）+ A を opt-in:**
- `void Index::optimizePrefetch(const std::vector<std::vector<float>>& cal_queries, int k, const SearchParams& base, const PrefetchTuneOpts& opt = {})` を追加。
- `cmd/sub_bench.hpp` の既存 **`WARMUP=200`（行116–121）を較正フェーズに転用** — warmup query でそのまま grid search、その後の本計測に tuned 値適用。ベンチ改変は最小。
- load 時 auto は `PrefetchTuneOpts{auto_on_load=true, cal_source=DBSample}` の opt-in のみ。既定 OFF ゆえロールバック＝何もしないと現行同値。

### 2.3 較正 query の出所

1. **実 query workload があれば最良**（bench では HDF5 `test`、production では呼び出し側提供）。
2. **無ければ DB ベクトル sample を pseudo-query に**（`raw_flat_` から strided に 1000 本抽出、自己近傍を除外）。Glass も 1000 query 較正 → **N=1000 を既定**。
3. 較正 query 数・k は base の探索負荷を代表すること（同じ ef/n_probe/beam_mode で計測）。

### 2.4 tuned 値の保持方法（フォーマット非変更を最優先）

```cpp
// SearchContext.hpp / Index.hpp: メモリ内のみ。フォーマット非関与。
struct PrefetchTune {
    int seed_pfah   = 0;   // 0 = 現行 constexpr 既定を使う（未較正）
    int beam_pfah   = 0;
    int sq8_pfah    = 0, sq4_pfah = 0, sq2_pfah = 0;
    int scan_pf_dist= 0;
    int beam_pl     = 0;   // 0 = full（現行）; >0 = 先頭 pl line のみ SW prefetch
    // …経路ごと
    bool active     = false;   // false → 全経路が現行 constexpr にフォールバック
};
```
- Index に `mutable PrefetchTune prefetch_tune_;` を持つ。**`mutable` は既存先例あり**（Index.hpp:426 `mutable ctx_pool_`, :432 `mutable rebuild_max_seeds_`）→ `const search()` から読める。
- 各 hot loop は `const int PFAH = prefetch_tune_.active && prefetch_tune_.beam_pfah>0 ? prefetch_tune_.beam_pfah : 36;`（`sq4_pfah` の既存パターンを全経路へ一般化）。
- **`SearchParams` にも per-query override を追加**（`sq4_pfah` に倣い `beam_pfah` 等）→ bench の A/B 掃引が index 再構築なしで可能。優先順位: `params.*_pfah` > `prefetch_tune_.*` > `constexpr` 既定。
- **任意 advisory ファイル `<index>.prefetch.json`**: `optimizePrefetch` の結果を書き出し／load 時に「あれば読む」だけ。**無くても load 成功・meta_version 不変・既存 index 完全互換**。これは format ではなく side note 扱い。

### 2.5 grid search アルゴリズム（決定的コア）

```text
best = default_config; best_qps = measure(default_config)   // default を基準に含める
for cfg in grid(po × pl, 対象経路):                          // 列挙順は固定（決定的）
    qps[cfg] = median_of_R( measure(cfg, cal_queries) )      // R 回反復
adopt cfg* = argmax qps  ただし  qps[cfg*] ≥ best_qps × (1 + MIN_GAIN)
             （閾値未満なら default 据え置き = 安全側）
tie-break: qps 同点は (po 小, pl 小) の辞書順 → 決定的
```
- **default を常に候補に含め、`MIN_GAIN`（例 +3%）を超えた時のみ採用** → 「較正が外れても最悪 default」を保証（glove/nyt 回帰なしの構造的担保）。
- 経路ごとに独立最適化（coordinate descent）で組合せ爆発を回避: fp16beam → seeding → SQ → scan の順に 1 軸ずつ確定。

---

## 3. 計測設計（較正の再現性）

- **反復と判定:** 各 cfg を **R=3 回**計測し **中央値 QPS** を採用（thermal/CPU 競合の外れ値を除去）。採用は §2.5 の `MIN_GAIN` gate（default 比 +3% 以上）。
- **選択の安定性検証:** 較正を独立に **3 回**走らせ、選ばれた cfg* が **一致 or 全て default** なら安定と判定。ばらつく（cfg* が回ごとに変わる）場合は **default 据え置き**（＝その経路は latency-hiding 余地が計測ノイズ以下 → tuning 無益）。B1 の教訓（カーネル理論 ≠ 実効ボトルネック）を計測ゲートで機械的に担保。
- **thermal/競合対策:** round5b プロトコル準拠 — `flock -x` で単一プロセス、default と各 cfg を **交互**計測（先行 thermal edge を相殺; B2 doc §80T 参照）、80T は同順位交互 ×3。
- **per-dataset 差:** 較正は **index 単位（=dataset 単位）**。sift(D128,4line)/glove(D100,4line)/nyt(D256,8line) は D・degree・cluster 密度が違い最適 po/pl が異なる → tuned 値は per-index に保持、共有しない。
- **計装整合性（B1 §4 教訓）:** 較正 harness の param は **inline 展開**で渡し（複数語シェル変数の非展開バグ回避）、`search()` 入口で実効 param を計装確認してから A/B 確定。

---

## 4. TDAD 方針

**RED→GREEN、既存 unit suite（AVX2 native + SDE icelake）に追加。**

1. **正しさ不変（prefetch は結果に影響しない）** — `tests/`:
   - 同一 index・同一 query 集合で、`PrefetchTune` を {全経路 po=0（=現行既定）, po=1（最小）, po=64（過大）, pl=1, pl=full, active=false} と振っても、**返却 top-k の (id 列・distance) がビット完全一致**。
   - property test: ランダム po/pl 100 通り × 複数 query → 全て reference（active=false）と一致。
   - `__builtin_prefetch` は hint ゆえ範囲外アドレスでも UB でない点を、境界（id≈N, 末尾ノード）で確認。
2. **tuner の決定性** — grid 列挙・argmax・tie-break が**計測タイミングから分離して決定的**であることを検証:
   - `measure` を**注入可能**にし（mock timer で cfg→固定 QPS 表を与える）、同一入力で `optimizePrefetch` が**常に同じ cfg* を返す**。tie（同 QPS）で (po小,pl小) 辞書順が選ばれる。
   - `MIN_GAIN` 未達表 → **必ず default** を返す。
3. **ロールバック等価** — `active=false`（既定）時、tuned 経路が**現行 constexpr と同一の実行**（recall・QPS が main とビット/誤差一致）。fresh-build A/B で main と数値一致を確認。

---

## 5. 成功基準・ロールバック

**成功基準:**
1. **sift-128 1T 0.995 帯: iso-recall で QPS +10〜20%**（対 main fresh-build A/B、交互 ×3）。
   - **gap 見込みの正直な見積り:** Glass 1.3x gap は **6 機構の合成**（research §4）で prefetch はそのうち **1 つ**。prefetch 単独で 1.3x 全消しは非現実的。**目標は gap 1.3x → 1.1〜1.2x**（部分回収）。1.3x を全て埋めるには integer VNNI / bitset / LinearPool 等の別レバー（別 Round）が要る旨を明記。
2. **glove-100 / nytimes-256 1T: 回帰なし**（`MIN_GAIN` gate により未較正 or 非改善なら default 据え置き＝ byte 一致）。
3. **80T champion 回帰なし**（同順位交互 ×3、±25% thermal band 内）。tuned 値は per-query ロジックゆえ thread 数非依存だが、prefetch buffer 圧は thread 数で変わり得るので 80T で別途確認。
4. **全 unit PASS**（AVX2 native + SDE icelake-server）。

**ロールバック:** tuner off（`optimizePrefetch` 未呼び出し / `active=false`、既定）で **従来固定深さと完全一致**（実行パス・定数・recall・QPS）。advisory json を消せば load も現行同値。**フォーマット非変更ゆえ index 再構築・再配布は一切不要。**

---

## 6. seeding scan への適用評価（正直な効果見込み）

**B1 negative-result（`2026-07-08-b1-negative-result.md` §2 根本原因）の確定事実:** beam seeding の **packed 4-bit code scan** は **load-latency bound**。148k member の連続 packed code を DRAM/L3 から読み、float カーネルの compute は load latency 下に隠れている。

**seeding 経路を 2 種に分けて評価する（混同禁止）:**

| seeding サブ経路 | アクセス様式 | HW prefetcher | SW prefetch 深さ tuning の余地 |
|---|---|---|---|
| **packed code scan**（ScanTier `PF_DIST`=12 / gpq4 over `cluster_local_blocks_`・`rpq_blocks_`） | **連続**（cluster ごとに contiguous block を線形 sweep） | **良く効く**（sequential stream 検出） | **小**。B1 が load-latency bound を実測。HW prefetcher が既に尾を追う → SW 深さを変えても wall-clock はほぼ動かない見込み。**過大 po はむしろ prefetch buffer/帯域を浪費し得る**（B1 の 2-pass 純増と同じ罠）。効果薄と予想。 |
| **survivor/seed fp16 rescore**（`SEED_PFAH`=16, Index.cpp:2360 / ScanTier:484） | **random gather**（survivor/seed id が `raw_flat_` に散在） | **効かない**（random DRAM） | **中〜有**。散在 gather は latency-hiding が効く典型。SEED_PFAH の po tuning はここで意味を持つ。pl（部分 line）は fp16 L2 が全 line を要するため効果限定。 |

**結論（seeding への適用是非）:**
- **packed code scan の po tuning は本命ではない** — B1 が示した通り load-latency/連続アクセス支配で、SW prefetch 深さの限界効用は小さい。較正 harness が **`MIN_GAIN` gate で自動的に「default 据え置き」を選ぶ**はずで、これは想定内・正しい挙動（tuner が「効かない所は触らない」を機械判定）。
- **効く可能性があるのは random gather 側（SEED_PFAH の seed fp16 rescore）**。ただし seeding 全体の wall-clock は packed scan が支配的なため、seed rescore の po 改善が**総 QPS に効く幅は限定的**（seed の 65–87% は scan、rescore は残り）。
- **∴ 5C の主戦場は seeding ではなく fp16 beam neighbor scoring（Index.cpp:2857 `PFAH`）**。ここは beam 展開ごとに隣接 id が `raw_flat_` を random gather する経路で、latency-hiding の余地が最も大きく、sift-128 1T の支配経路。seeding は「効けば拾う（gate 任せ）、期待は控えめ」という位置づけが正直な評価。

---

## 7. 実装差分の見取り（ゲート後、参考）

- **SearchContext.hpp:** `PrefetchTune` 構造体 + `SearchParams` に `beam_pfah/seed_pfah/sq8_pfah/sq2_pfah/scan_pf_dist/beam_pl`（`sq4_pfah` に倣う。default 0＝現行）。
- **Index.hpp/.cpp:** `mutable PrefetchTune prefetch_tune_;` + `optimizePrefetch(...)`。§1.2/§1.3 の 12+2 経路の `constexpr` を `params>tune>constexpr` 3段フォールバックに置換（`sq4_pfah` の 1 行パターンを一般化、hot loop の構造・分岐は不変）。
- **cmd/sub_bench.hpp:** WARMUP を較正に転用する opt-in path（`--tune` フラグ）+ tuned param の bench 露出。
- **任意:** `<index>.prefetch.json` の save/load（advisory、非必須）。
- **変更規模: 小〜中**（hot loop は定数→変数化のみ、新カーネル無し、フォーマット不変）。B3 Phase1（encode+format+estimator 変更）より小さい。

---

## 8. 一次ソース / 参照

- Glass `Optimize()` / po·pl grid: research §4（`pyglass` `graph_searcher.hpp` `Optimize`、`simd/prefetch.hpp`）。
- B1 load-latency bound: `2026-07-08-b1-negative-result.md` §2。
- ベンチプロトコル: `2026-07-07-round5b-fastscan-design.md`、B2 80T 交互手順。
- ArcFlare 現状（read-only 確認）: `SoAGraph.hpp:494-548,668-672`、`Index.cpp:214,2358-2418,2856-2867,2995,3279,3339,3477,3811,3923,3940,4135,4215`、`ScanTier.cpp:342,484`、`SearchContext.hpp:289-292`（`sq4_pfah` 先例）、`Index.hpp:426,432`（`mutable` 先例）、`sdks/python/src/arcflare_binding.cpp:275,335`（sq4_pfah 露出先例）。
