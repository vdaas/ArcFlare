# B3 Phase 2 実装結果 — SymphonyQG 型 implicit rerank (2a)

**日付:** 2026-07-09 / **担当:** b3-phase2-implicit / **branch:** feat/b3-phase2-implicit (base main@8ad1d6f)
**設計 doc:** `2026-07-07-b3-rabitq-design.md` §3 / **Phase 1 指示:** `2026-07-09-b3-phase1-results.md` §3.5 / **research:** §2

---

## 0. サマリ

- **implicit rerank（2a, 本命）**: SQ4/SQ8 batch beam で **visit(pop) 時に exact fp16 距離を計算して result pool を seed**、未展開 pool 残・angular expansion 候補も exact 採点し、**末尾の一括 fp16 gather rerank を撤去**。toggle `AF_IMPLICIT_RERANK`（off 既定=explicit と bit-identical）。
- **成果（POSITIVE）**: NYTimes-256 SQ4 1T worst-case（ef=160）iso-recall で **implicit-pure +10.5% QPS（recall 完全一致 0.8832）**。gather カウンタで **explicit 2650.9 rescores/query → implicit-pure 0.0**（末尾 gather 撤去を実測）。rerank phase 431μs→80μs。
- **exact-term サブトグル（visit 削減レバー）**: ef=160 では不発（−1.3%）。glove 低 ef 帯で処遇判定（§4）。
- **全 unit テスト PASS（AVX2, AF_SQ4=ON で 20/20）**。toggle-off bit-identical・動的更新（SQ4-beam self-retrieval 80/80）確認済。

## 1. 統合点（現 main, 5C/Phase1/task4/task6 マージ後の実行番号）

Explore で再特定（設計 doc の ~3900-3961/BeamSearcher~233 は陳腐化）:
- batch beam loop: `while(lp.has_next())` **L2976** / frontier `dx=lp.data_[cur_].dist` **L2977** / pop **L2986** / **`results.push_back({implicit?dxf:dx, x})` L3022**。
- 未展開 flush **L3925-3935**（implicit 時 exact）、post_dabs **L4245**、最終 rerank 分岐 **L4425**（`(fp16 && rf<=1) || implicit_active` で no-op）、FP32 hybrid gather **L4475**（implicit は非進入）。
- angular expansion `expand_neighbor` **L4356**（implicit 時 exact fp16 採点）。
- 関数スコープ `implicit_active = implicit_rerank && use_batch && !use_fp16_beam && !raw_flat_.empty()`。

## 2. correctness

visit 頂点は必ず exact 距離で pool に seed され、未展開残・expansion も exact 採点 → **result pool は全 exact**。admit 判定が exact ゆえ top-k は exact 順（design 3.1）。
- **implicit-pure**（termination を approx のまま維持）: visited 集合が explicit と不変 → **recall 完全一致**（gather 撤去の帰属を分離）。実測 recall Δ=0。
- **implicit-exact-term**（`AF_IMPLICIT_EXACT_TERM`, term_eps 下で dk_fp16 exact 駆動）: 枝刈りが変わり recall は経験的（≥ explicit−0.001 を hard floor）。
- **toggle off 既定で explicit と bit-identical**（全 implicit コードは implicit_active ガード下）。

テスト `test_implicit_rerank.cpp`（静的, SQ4 beam）: (i) explicit 決定的 (ii) pure recall==explicit・exact-term recall≥explicit−0.001 (iii) 返却距離=true exact L2 (iv) 動的: insert 80→SQ4-beam self-retrieval 80/80・insert+remove 後 recall 維持。

## 3. 実測 — 3-way A/B（explicit / implicit-pure / implicit-exact-term）

**プロトコル**: 私有 index（champion aqindex+idmap から buildMultiTier 再生成, sq4 codes 込）、同一 config で env 切替、`flock`、inline 引数、gather は AF_PROFILE `[AF_GATHER]` で裏取り。

### NYTimes-256 SQ4 1T ef=160（worst-case, iso-recall）
| variant | recall | QPS | vs explicit |
|---|---|---|---|
| explicit | 0.8832 | 541 | — |
| **implicit-pure** | 0.8832 | **598** | **+10.5%** |
| implicit-exact-term | 0.8831 | 590 | +9.1% |

gather: explicit **2650.9 rescores/query → pure 0.0**。hops(visits): explicit=pure=67.8（pure は visited 不変）。

**帰属分解**:
- **explicit→pure（gather 撤去）= +10.5%**。予想外に大きい。**機序（本 doc の核心）**: explicit は angular expansion 候補を **coarse で採点 → 末尾 gather で全 ~2650 候補を fp16 再採点**（＝expansion 候補を coarse+fp16 の**二重採点**）。implicit は expansion/visit で **fp16 を 1 回だけ**計算し gather を撤去 → 冗長パス排除。**Phase 1 の「scalar in-loop < batched-end SIMD」懸念は、explicit 側が expansion を二重採点していた前提の崩れにより成立せず**（仕事量が同じどころか explicit の方が多かった）。
- pure→exact-term（visit 削減）= −1.3%。ef=160 で枝刈りが visit をほぼ減らさず gate オーバヘッドのみ。

### NYTimes-256 ef sweep（iso-recall QPS, explicit vs implicit-pure, 全点 recall 完全一致）
| ef | recall | explicit QPS | pure QPS | ΔQPS |
|---|---|---|---|---|
| 100 | 0.8784 | 737 | 774 | +5.0% |
| 120 | 0.8800 | 661 | 702 | +6.2% |
| 160 | 0.8832 | 551 | 608 | +10.3% |
| 200 | 0.8855 | 475 | 536 | +12.8% |

**全点 recall 完全一致で pure が +5〜13% QPS**。利得は ef と共に増大（高 ef ほど expansion 候補増→explicit の coarse+fp16 二重採点の無駄が拡大）。

### GloVe-100 ef sweep（iso-recall QPS, explicit vs implicit-pure）
| ef | recall (exp→pure) | explicit QPS | pure QPS | ΔQPS |
|---|---|---|---|---|
| 150 | 0.9478→0.9478 | 257 | 262 | +1.9% |
| 250 | 0.9532→0.9536 | 236 | 239 | +1.3% |
| 350 | 0.9532→0.9535 | 230 | 235 | +2.2% |

**全点で pure が +1.3〜2.2% QPS・recall 同等以上**。glove の利得が nyt より小さい理由: glove は 1.18M で seed/scan 段が支配的（seed≈3300μs/query）ゆえ rerank 節約（483→101μs, −382μs）の総時間比が小さい。D=100 で fp16 gather 自体も nyt(D=256) より安い。gather: explicit **4067 rescores/query → pure 0.0**。

### exact-term 処遇（glove 低 ef 3-way, ef=120）→ **revert 確定**
| variant | recall | QPS |
|---|---|---|
| explicit | 0.9434 | 270 |
| implicit-pure | 0.9434 | **276** |
| implicit-exact-term | 0.9434 | 275 |

低 ef 帯でも **exact-term は pure に勝てず**（275 < 276、recall 同一で visit 削減が効かず gate オーバヘッドのみ）。nyt ef=160 でも −1.3%。∴ team-lead 規則により **exact-term サブトグル（`AF_IMPLICIT_EXACT_TERM` / `implicit_exact_term`）はマージ前に revert**（デッドコード方針、実装は git 履歴 commit 7cf0696 + 本 doc に記録）。visit 削減レバーは SQ4/SQ8 batch beam の動作点では有効域が見つからなかった（beam は crinn 収束で既に visit を絞っており、exact top-k による追加枝刈りの余地が小さい）。

## 3.9 Phase 1 設計指示の訂正（team-lead 要件）

Phase 1 成果 doc §3.5 は「Eb 下界 skip を traversal 内に置けば query 残差が amortize 済みで安価」と記した。**本 Phase 2 の確認で、この前提は ADC 採点系 beam mode に限られ、LUT 採点の SQ4/SQ8 batch beam では成立しない**ことが判明した: SQ4/SQ8 batch は隣接を sq4Dist/sq8Dist の LUT で採点し、query 残差 `q_rot−centroid`（adc_dist）を計算しない（ADC state も setup で `!use_coarse_e||use_sq8_e` ガードにより未構築）。∴ 本 Phase 2 の主対象（SQ4 beam）では Eb-skip を入れると 1b と同じ O(D) 残差再計算が復活する。従って Phase 2a は **Eb-skip を含まない素の implicit rerank**とし、Eb-skip は将来 ADC 採点経路 or 融合 layout で残差不要化できる場合のみ再検討する（Phase 2b/3）。

## 4. exact-term サブトグルの処遇 → **revert 済（commit 68163b9）**
nyt ef=160（−1.3%）・glove ef=120（275 vs pure 276）とも pure に勝てず → team-lead 規則により revert。`AF_IMPLICIT_EXACT_TERM`/`implicit_exact_term`/`AF_TERM_EPS` 配線を削除、実装は git 履歴 commit 7cf0696 に保存。test は 2-way（explicit/implicit）に縮小。

## 5. 既定値・ロールバック（**default ON 適用済み**, team-lead 承認）
- **implicit-pure は default ON**（`SearchParameters::implicit_rerank=true` + SearchConfig `env_int("AF_IMPLICIT_RERANK",1)`）。`implicit_active` ガードにより実効は SQ4/SQ8 batch beam のみ（fp16 default 経路は no-op）。
- **rollback: `AF_IMPLICIT_RERANK=0`** で explicit 経路（bit-identical）。`AF_RABITQ_X0` と同パターン。
- **フリップ実効確認（sanity, nyt ef=160）**: 素の bench（env なし）= **603 QPS（implicit）** / `AF_IMPLICIT_RERANK=0` = 548 QPS（explicit）、recall 両 0.8832。
- **両ビルド config で全 unit 再 PASS**: default（AF_SQ4 OFF, test_implicit_rerank は SQ4 非搭載ゆえ skip）20/20 / AF_SQ4=ON 20/20。
- フォーマット変更なし（§3.3 融合案は Phase 2b の将来課題）。

## 6. 80T 回帰 / 動的更新
**80T champion 交互×3（explicit vs implicit-pure, sq4 beam）— 回帰なし・むしろ gain**:
| dataset/ef | explicit QPS (avg) | pure QPS (avg) | Δ | recall |
|---|---|---|---|---|
| nyt ef160 | ~11004 | ~11665 | **+6.0%** | 0.8832 一致 |
| glove ef250 | ~7802 | ~8748 | **+12.1%** | 0.9532→0.9536 |

（3 round: nyt 11014/10970/11029 vs 11215/11576/12204、glove 8034/7630/7742 vs 8830/8917/8498。thermal 変動内で pure が一貫して上）。

**動的更新**: test_implicit_rerank (iv) で insert 80 → SQ4-beam+implicit **self-retrieved 80/80**（task#6 sq4 encode 機能検証を兼ねる）・insert+remove 後 recall 維持（0.5990）。task#6（sq4 codes insert 修正, main 8ad1d6f）と合わせ動的経路健全。

## 7. まとめ
Phase 2a（implicit rerank, gather 撤去）は **iso-recall QPS を 1T +5〜13%（高 ef ほど大）/ 80T +6〜12%、recall 完全一致**で改善する **POSITIVE な結果**。Phase 1（1b, 負）と対照的に、機構でなく「適用位置」が正しく（visit 時に fp16 を 1 回計算し末尾 gather の冗長二重採点を排除）、副次データ構造もフォーマット変更もなし。exact-term（visit 削減）は不発で revert。次段: default ON 承認 → マージ。

**code-review 反映**: (1) rerank_sq8 が implicit の exact pool を SQ8 で上書きする Critical を `!implicit_active` ガードで修正、(2) exact-term revert 後に dk_fp16 維持を use_fp16_gate 限定に戻し hot-path の無駄を排除。

**future work（code-review 指摘の最適化・本 2a では未実施）**: implicit 時の angular expansion は現状 feef 早期棄却ガード（`use_feef` が `use_fp16_beam` 依存）が効かず全隣接を fp16 採点している。implicit 下で `lp.data_[k_out-1].dist` は fp16 スケールなので feef gate を implicit にも拡張すれば expansion のさらなる削減余地がある（recall 影響の再検証が必要ゆえ Phase 2b で扱う）。Phase 2b（§3.3 融合 co-located layout）は更なる gain と Eb-skip 再活用の余地。
