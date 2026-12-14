# setup / seed 削減 (t-setup): 結果と負の結果 (2026-11-05)

<!-- doctest: skip-file recorded benchmark reproduction command; needs a prebuilt sift-1M index and an HDF5 dataset -->

base 29c7f0b、sift-1M champion (`...-l2-sq4-hnswgraft`、np1 ef32 ncs16 teps0.4、recall_annb 0.9469)。
TR 3990X (Zen2, AVX2)、solo 1T `taskset -c 3`、`flock -x /tmp/dig5_bench.lock`、busy cores(0-31) <= 1 の run のみ採用。
生データ: `/tmp/claude-1000/-home-kpango-go-src-github-com-vdaas-ArcFlare/5b1d35c6-355f-42ac-843e-d3331d7ed924/scratchpad/setup/sweep-sift.jsonl` (90 run = base/cap128/cap256 x 6 config x n=5、sift のみ)。§1・§2 末尾の cap 掃引・§3・§4 の数値はこの jsonl に含まれない単発/別 run の記録 (生データ未保存) である。

## 結論

- **ライブラリ (src/ include/) は無変更**。champion 経路は構成上 bit-identical。
- 近似レバーは既存の `SearchParameters::cap_cluster_members` (C API `arcflare_c.h` にも既存)。bench に
  `--cap-members=N` を公開しただけ。新 SearchParams フィールドは不要だったので作っていない。
- sift (L2) で等 recall QPS は recall 0.94〜0.997 の範囲で **+3.1〜9.7%** (base 曲線への線形補間による推定、cap128/256 の全 10 点)。うち recall ≈0.985 の 2 点 (+4.4% / +3.1%) は ±5% のノイズ帯内。recall 0.887〜0.889 の +11.5〜12.1% は base 下端からの**外挿**。**angular (glove-100) では効果なし** (下記)。
- 既定 (cap=0) は従来どおり。opt-in のまま。

## 1. 時間の出どころ (測定)

AF_PROFILE build、solo の段階別 (us/query)。setup のうち `srht=0.2`、`lut=1.2`、`enc=0.3` はいずれも小さい。
(この run は busy=32 の汚染下だったため絶対値は不採用。比率と、srht が 0.2 us 桁である事実のみ使う。)

| 候補 | 判定 | 根拠 |
|---|---|---|
| `buildGlobalLUT16` 内の 2 回目の SRHT (`search()` が既に `ctx.q_rot` を計算済み) | **見送り (負)** | 0.2 us / 約 77 us = 約 0.3%。閾値 ±5% を大きく下回る |
| centroid probe の全走査削減 | **前提が違った** | `nearest_2level` は P==S_ のとき既に `nearest_full_bounded` (三角不等式で厳密に枝刈りする fp16 走査)。「毎 query 256KB 全走査」ではない。厳密な枝刈りを超える安全な削減策は今回見つけていない |
| seed の RPQ cluster 走査 (約 1089 eval) | **採用 (近似, opt-in)** | `cap_cluster_members` で評価数を削る |

## 2. 結果 (sift、n=5 中央値、cap は 128 / 256)

固定 config の QPS 差は recall が下がった分を含むので、**base 曲線 (各 config の中央値) を cap 版の recall に線形補間**して
等 recall 比較にした。補間は推定であり実測ではない。

| config (np,ef,ncs) | cap | recall_annb | cap QPS | base@同 recall (補間) | 差 |
|---|---|---|---|---|---|
| 1,20,16 | 128 | 0.8874 | 20228 | 18039 (**外挿**) | +12.1% |
| 1,20,16 | 256 | 0.8885 | 20016 | 17957 (**外挿**) | +11.5% |
| 1,32,16 | 128 | 0.9456 | 15070 | 13738 | +9.7% |
| 1,32,16 | 256 | 0.9460 | 14989 | 13709 | +9.3% |
| 1,48,16 | 128 | 0.9735 | 11448 | 10638 | +7.6% |
| 1,48,16 | 256 | 0.9736 | 11198 | 10627 | +5.4% |
| 1,64,16 | 128 | 0.9852 | 9141 | 8754 | +4.4% (±5% 内) |
| 1,64,16 | 256 | 0.9851 | 9046 | 8771 | +3.1% (±5% 内) |
| 2,96,32 | 128 | 0.9938 | 6296 | 5909 | +6.6% |
| 2,96,32 | 256 | 0.9939 | 6312 | 5875 | +7.4% |
| 2,128,32 | 128 | 0.9968 | 5321 | 5045 | +5.5% (run 間 min/max が広い) |
| 2,128,32 | 256 | 0.9970 | 5436 | 4989 | +9.0% |

- 0.887 の点は base 曲線の下端 (0.8909) より低く、最初の区間で外挿している。0.90 帯の厳密値は別途 base 側 ef を下げた測定が必要。
- 1,64,16 の cap128 は min/max が 6856〜9320 と 1 run だけ外れている。中央値は影響を受けないが、ばらつきは大きい。
- 固定 config での recall 低下 (cap128): ef20 -0.0035、ef32 -0.0013 (0.9469 -> 0.9456)、ef48 -0.0007、ef64 -0.0003、
  np2 ef96 -0.0004、np2 ef128 -0.0002。ef が小さいほど (シード品質が効く低 recall 帯ほど) 低下が大きい。
- (単発・生データ未保存) cap=128: 14973, 96: 14768, 64: 14874, 32: 14765 QPS (np1 ef32)。cap を 128 未満にしても QPS は伸びなかった。n=1 なので参考値。

## 3. bit-identical の確認 (別 run、生データは AF_DUMP_IDS の ids.bin のみで jsonl 外)

全 10k クエリの id (`AF_DUMP_IDS`、int32 x k):

| 比較 | 一致クエリ | 備考 |
|---|---|---|
| 既定 run1 vs run2 | 10000 / 10000 (`cmp` 一致) | 決定的 |
| 既定 vs cap128 | 8619 / 10000 | 集合の重なり 0.9865 (近似なので不一致は想定どおり) |
| 既定 vs cap256 | 8750 / 10000 | 重なり 0.9884 |

既定経路が base バイナリと一致することは、`git diff --numstat -- src include sdks` が空であること (= ライブラリ無変更) で担保。
base バイナリ自体には id ダンプが無いので、base と新バイナリの id 直接比較はしていない。

## 4. glove-100 (angular): 効果なし (単発 run、生データ未保存)

np4 ef256 ncs64 sq4、annbfix hdf5。既定と `--cap-members=128` で id が全クエリ一致 (`cmp`)、QPS 1487 vs 1489 (ノイズ)、
recall_annb 0.9573 (既存 baseline と同値)。`Index.cpp` の `take` は angular では `members.size()` 固定で cap を読まない (L2467 付近)。

## 5. 注意 / 未解決

- **cap の「先頭 N 件」は centroid に近い順ではない。** `ensureClusterTables()` (ScanTier.cpp) は member を
  未回転の `raw_flat_` と、SRHT 回転後の空間で学習された `kmeans_->centroid()` の距離でソートしている
  (KMeans は回転済みベクトルで学習: Index.cpp buildMultiTier)。空間が食い違うので、実質ほぼ任意の部分集合。
  それでも recall がほぼ落ちないのは、beam と後段 rerank が吸収しているため。
  **正しい空間でソートすれば同 cap での recall は改善する可能性があるが、member 順が変わるので既定経路が
  bit-identical でなくなる (impact-C)。今回は触らず、フォローアップ候補として残す。**
- 近似の利得は sift 1 データセットのみ。fashion-mnist / nytimes は未測定。
- contended (`--contend=30`) は未測定。cap は line 数/query を減らす方向なので contended でも効く可能性があるが、推測。
- solo 1T、AVX2 の同一マシン相対比較。絶対値は別 ISA の公開値と比較しない。
- 今回のスイープは base 側の ef を 0.90 まで下げていないため、0.90 帯は外挿。

## 6. 再現

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAF_SQ4=ON -DAF_SQ8=ON && cmake --build build --target arcflare_cli -j4
AF_DUMP_IDS=/tmp/ids.bin taskset -c 3 build/cmd/arcflare bench <idx> <hdf5> 10 1 32 16 8 -1 -1.0 -1.0 1 sq4 0.0 -1.0 -1.0 -1.0 0 -1 -1 0 -1.0 0 0.4 --cap-members=128
```

ctest: 38/38 passed (`test_seed_cap` を含む)。`test_seed_cap` は既存挙動の契約テストで、実装変更が無いので RED 先行ではない。
