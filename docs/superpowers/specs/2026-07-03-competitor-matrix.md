# ArcFlare vs Glass / ScaNN / NGT-QG — 同一マシン実測マトリクス（ドラフト）

環境: TR 3990X (Zen2, AVX2), 1T=単発逐次+warmup200, 80T=並列/バッチ, flock直列化, 静穏時測定。
ArcFlare = feat/beat-competitors 981c68d + hnswgraft インデックス。
Glass = pyglass d2296ec source (HNSW R=32/50, SQ8U+FP16 refine)。ScaNN = 1.4.2 (docker py3.12)。
比率 = AF_QPS / 競合QPS（同recall近傍で内挿、+X% は AF 優位）。

## SIFT-128 (L2)
| recall | AF 1T | Glass 1T | ScaNN 1T | AF 80T | Glass 80T | ScaNN 80T |
|---|---|---|---|---|---|---|
| ~0.985 | 6180 (sq4np1) | 7858 | 4801 | **134810** | ~120k内挿 | 98270 |
| ~0.995 | 3928 (sq4np2ef112) | 5092 | 3659(0.993) | **85281**(0.9963) | 89873(0.9954) | 65421(0.993) |
| ~0.9986-0.999 | **1927**(0.9989) | 1437(0.9991)/2612(0.9986) | 1258(0.9992) | **51742**(0.9988) | 54651(0.9986) | 40864(0.9992) |
verdict: 1T高recall AF+34%(vsGlass)/+53%(vsScaNN)、1T 0.995帯のみ Glass -23%。80T は 0.985 で +37%(vsScaNN)、0.996+ でほぼ互角〜勝ち。

## GloVe-100 (angular)
| recall | AF 1T | Glass 1T | ScaNN 1T | AF 80T | Glass 80T | ScaNN 80T |
|---|---|---|---|---|---|---|
| ~0.946 | 1090 | 792 | 3895 | 25702(0.9460) | 19121 | 87150 |
| ~0.986 | 365(0.9861) | 416(0.9856) | ~1500 | 8411(0.9859) | 8528(0.9856) | ~55000 |
| ~0.992 | 198(0.9924) | 未到達(R32)/内挿<200 | 1183 | 4049(0.9923) | 未到達 | 56504 |
verdict: vs Glass 互角〜AF勝ち(中recall+38%, 0.992帯はGlass未到達)。**vs ScaNN 大負け(1T 3.6-6x, 80T 3.4-14x)** — 異方性量子化スキャン(AH+LUT16)が必要な領域。K4096/rpq64 実験は否定的結果（K1024維持）。

**【2026-07-25/26 world1ミッション訂正】上記のscan_tier関連verdictは撤回・大幅訂正。** 上表の数値は全て champion beam 経路（グラフ探索）のもの。champion index の RoutingPQ が auto-default(M=16, D_sub=8)のままscan_tier(IVFバッチスキャン)を評価すると誤って「beamに全recall帯でPareto支配される」という結論に至るが、`rebuild_routing_pq(64)`(D_sub=2)で再訓練すると**scan_tierがbeamを0.91-0.995recall帯全域で支配**する（機序: 粗いフィルタ(D_sub=8)はscan_reorder=8000-64000を要するがD_sub=2は300-8000で足りる、heap管理コストの1桁差）。さらにScaNN実カーネル(`lut16_avx2.inc`)の設計原理を移植した「deferred mask-shift」LUT16累積カーネルをmainへ実装済み(bit-identical、+10-16% E2E追加)。
- **vs ScaNN 1T(scan_tier+rpq64+mask-shift)**: ~2.7-3.5x(0.90-0.97帯)、tailは10-15x — 旧beam経由の3.6-6xより明確に改善。
- **vs ScaNN 80T(harness実測)**: **むしろ3-16xまで悪化**(tail 0.98超で最大)。原因は新たに発見: beam経路(グラフのポインタチェイス、レイテンシ律速・低MLP)がTR3990Xの物理コア数(64)を超えると絶対的にQPS後退する(-2.2〜-14.4%)一方、scan_tierはSMT込みでも健全にスケールする。真因はCCXあたり物理コア数(4)由来のper-CCXローカルL3帯域/MSHR占有飽和という密度上限(SMT仮説は反証済み)であり、単純なスレッド配置最適化では解消しない。glove-100はscan_tierのrecall天井(~0.9945)が低く、それを超える高recall帯がbeam依存のため、この密度上限の影響を強く受ける。
- **algos.yaml配線済み**(`a140-ang-m96k1024-hnswgraft-rpq64-scantier`run-group、commit 240ada5@ann-benchmarks)。詳細: `@fix_plan.md`の`scantier-rpq64-champion-factcheck`/`lut16-maskshift-kernel-impl`/`rpq64-champion-index-build-and-wire`/`beam-t80-ccx-bandwidth-investigate`各行、`AGENTS.md`の該当日付エントリ参照。
- **recall天井は本物のアーキテクチャ限界と確定(2026-07-26/29)**: K=1024でscan_reorderを8000→262144(32倍)まで拡大してもrecall=0.99468で完全に頭打ち(np=1024がK=1024全パーティション走査という上限に達しているため)。K=2048へのパリティ化(nytimes-256で検証、同型の帰結を推測)でも天井は動かない見込み。したがって「scan_tierのrecall天井を押し上げてbeam依存の高recall帯(T80のCCX密度上限が効く帯)を縮小する」という緩和策は現時点で手詰まり——glove-100のT80高recall帯vsScaNN劣勢は構造的制約の候補として扱う。
- **beam側の作業セットフットプリント縮小策(フル設計モード3回目、2026-07-29)の結論**: 唯一実用的な部分的改善は**SQ4ビーム**(既存実装済み、CMakeフラグ有効化のみ)——同recallで全スレッド数でfp16の1.6-1.9倍速く、T32→T80後退幅も-13.1%→-4.65%に緩和(完全解消ではない)。SQ8ビームは無効果。coarse-RPQビーム(グラフ側量子化コードを主距離として使う)はbeam経路単体としては+33-62%の速度改善だが、グラフ走査依存構造自体は変わらずT80スケーリング形状はfp16と同一のまま(T32ピーク→後退)——scan_tierとのギャップはT1(1.66x)からT80(4.8-4.9x)へ拡大し、T80問題の解決策としては不採用。prefetch深さ調整は無効(既存既定値が既に最適)。
- **SQ4ビーム配線・最終結果(2026-07-29、commit d9b9d88@ann-benchmarks)**: glove-100 championのrecall帯全域でT1/T80両方sweep、**vs ScaNNギャップがglove-100 T1 3.7-8.4x→3.2-7.5x、T80 4.1-29x→2.7-14.5x(recall≥0.97でほぼ半減)**。nytimes-256は一般化良好(recall parity、QPS+9-152%)、recall0.93-0.95帯では**vs ScaNNで実際に僅差勝利**(T1比1.02-1.04x、T80比0.96-1.05x)。既知の落とし穴: `beam_mode='auto'`はAF_SQ8/AF_SQ4両方有効時にSQ8を優先してしまうため、SQ4を使うには明示指定が必須。ギャップは半減したが解消はしていない(glove-100高recall帯は依然ScaNNが2.7-14.5倍優位)——CCX密度上限問題への対処としては部分的勝利。

## GIST-960 (L2)
| recall | AF 1T | Glass 1T | ScaNN 1T | AF 80T | Glass 80T | ScaNN 80T |
|---|---|---|---|---|---|---|
| ~0.978-0.98 | 443(0.9864,sq4) | 115(0.9798) | 579(0.978) | ~4500内挿 | 925 | 2482 |
| ~0.991 | 302(0.9907) | 未到達 | 365(0.991) | **3236**(0.9907) | 未到達 | 2309 |
| ~0.9968 | 161(0.9968) | 未到達 | 157(0.998) | 1844 | 未到達 | 1307 |
verdict: vs Glass 圧勝(2.6-3.9x, 高recall未到達)。vs ScaNN: 80T +40%、1T -17%(0.991)〜互角(0.997)。

## NYTimes-256 (angular)
| recall | AF 1T | Glass 1T | ScaNN 1T | AF 80T | Glass 80T | ScaNN 80T |
|---|---|---|---|---|---|---|
| ~0.96-0.966 | 501(0.9657,fp16) | 551(0.9631) | 756(0.960) | ~7000内挿 | 4523(0.9640) | 12466(0.960) |
| ~0.975-0.977 | **350**(0.9749,sq4) | 280(0.9743) | 468(0.977) | 5693(0.9749) | 2844(0.9743) | 8285(0.977) |
| ~0.980 | 140(0.9803) | — | 285(0.985) | 2756(0.9802) | — | 4722(0.985) |
verdict: vs Glass AF勝ち(1T+25%, 80T 2x)。vs ScaNN 1T -25%〜/80T -31%（中recallの残ギャップ、glove と同根）。

**【2026-07-25/26 world1ミッション訂正】上記もglove-100と同様に champion beam 経路のみの数値であり大幅訂正が必要。** `rebuild_routing_pq(64)`(D_sub=4 @ D=256)でscan_tierがbeamをT80含め全域で支配することを確認。
- **vs ScaNN 1T(scan_tier+rpq64+mask-shift)**: ~1.35-3.6x — 旧beam経由(-25%〜、実質1.3x以上)より明確に改善。
- **vs ScaNN 80T(harness実測)**: **中recall帯(0.90-0.97)でArcFlareが実際に勝利(+8〜+108%、不均一)**。0.98超のbeam専用tail帯のみ大幅劣勢に転落(glove-100と同じCCX密度上限の影響、ただしnytimes-256はグラフサイズがglove-100の1/4程度のため悪化幅は小さい)。
- glove-100と対照的に、nytimes-256はミッション核心のScaNNギャップが**T80中recall帯で実際に解消(逆転)**した初のセル。詳細は`@fix_plan.md`参照。
- **【2026-07-26/29追加訂正・重要】上記「scan_tierがbeamを支配」という記述はT80(バッチ/スループットモード)限定の現象であり、T1(単発クエリ)では成立しない**——nytimes-256のT1で実測値を直接比較(champion beam `a140-ang-m96k1024-hnswgraft-teps`のnp=8/1024=0.9750@310・np=16/2048=0.9803@167・np=32/4096=0.9819@99 vs scan_tier(rpq64)のnp=224/6000=0.9735@259・np=384/20000=0.9817@103)した結果、T1ではbeamとscan_tierはほぼ拮抗(一部beamが上回る)と確定。**glove-100はT1でもscan_tierが明確に優位(訂正なし)——この訂正はnytimes-256限定**。また、K=2048へのパリティ化(ScaNN nl=2000と141.6点/partitionでほぼ完全一致)を試したが、recall天井は改善せず(0.9819→0.9819)、低中recallで+14-19%改善する一方recall≥0.97では-12〜-35%後退するというtrade-offのみで、tail帯の劣勢改善には至らなかった(`nytimes-k2048-parity-build`タスク参照)。

## Fashion-MNIST-784 (L2)
AF: 1T 0.9992@5453 / 80T 0.9991@104092, 0.9997@61049
Glass: 1T 0.9998@2513 / 80T 0.9998@34441 | ScaNN: 1T 0.9997@3149 / 80T 0.9997@26341
verdict: **AF 全面勝ち** (1T ~1.7-2.2x, 80T 2.3-3x)。

## GloVe-25 (angular)
AF: 1T 0.9940@2410 / 80T 0.9939@77481 | Glass: 1T 0.9946@971 / 80T 0.9935@93239, 0.9945@69033
ScaNN: 1T 0.986@617 / 80T 0.996@63813
verdict: 1T AF 圧勝(2.5x vs Glass, 4-8x vs ScaNN)。80T 同recall帯で Glass/ScaNN と互角(±20%)。

## K4096/rpq64 実験（否定的結果・確定 → 【2026-07-25/26訂正】部分的に誤り、rpq64単体は大勝利と判明）
glove/nyt を K=4096 + routing_pq_m=64 で再構築・graft・実測（k4096-build agent）。
- scan-mode: rpq_m=64 は候補あたり 64 LUT 参照で per-candidate コスト増 → K4096 の候補削減を相殺し K1024 比で逆効果（glove 0.95帯 340-420 QPS vs K1024 0.9465@1090）
- graft-beam: recall 天井は向上（glove 0.986/nyt 0.974）するが QPS 300-600 で ScaNN に 7-11x 差
- 結論: 現行 K1024 構成を維持。GloVe/NYTimes の ScaNN 差は anisotropic 量子化 + LUT16 int8 バッチスキャンの導入（次期プロジェクト）が必要条件
- 副産物: rebuild_brute_force の再現性 SIGSEGV を発見（K4096/rpq64, OMPレース疑い, /tmp/dig2_rbf_segv.txt, 別タスク管理）

**【2026-07-25/26 world1ミッション訂正】この実験は「K=4096」と「routing_pq_m=64」を同時に変更しており、両者の効果を分離できていなかった。** K=1024を変更せずrouting_pq_m=64だけを単独適用する（`rebuild_routing_pq(64)`、K4096によるパーティション粒度2倍overshootを伴わない）と、scan-modeが劇的に改善しbeamを0.90-0.995recall帯全域で支配することが判明（glove-100 np=768/sr=4000: recall=0.9945@201 QPS(1T)、旧実験の「340-420 QPS」はK4096との組み合わせによる相殺効果であり、rpq64単体の性能を反映していなかった）。「anisotropic量子化+LUT16 int8バッチスキャンの導入が必要条件」という結論も誤りで、既存のRoutingPQ LUT16スキャン(scan_tier)を正しい設定(K=1024を維持したままD_sub=2/4のRoutingPQ、+deferred mask-shiftカーネル改善)で使うだけでvs ScaNN 1Tギャップは3.5-6x→2.7-3.5x(glove)/1.35-3.6x(nytimes)まで縮小した。ただしT80では新たに発見されたbeam経路のCCX密度上限問題により、glove-100は逆に3-16xまで悪化する一方nytimes-256は中recall帯で実際に勝利する（GloVe-100/NYTimes-256の各節参照）。教訓: 複数パラメータを同時に変更する実験は、個別のパラメータの真の効果を隠しうる — 特に「粒度を上げる(K)」と「フィルタを鋭くする(routing_pq_m)」のように相互作用しうる軸は、必ず単独でも実測すべきだった。

## NGT (ONNG) 実測 — QG は native ビルドの量子化コーデック欠陥で測定不能（caveat 付き）
- sift 1T: 0.9972@2369 / 0.9991@1162 → **AF 勝ち**（0.9989@1927 vs 0.9991@1162 = 1.66x; 0.995帯も AF sq4 3928 > NGT ~3000内挿）
- sift 80T: 0.9972@16014 / 0.9991@8159（P=64）→ **AF 圧勝**（0.9963@85281 = 5.3x）
- glove 1T: 0.9910@429 / 0.9970@261 → **NGT 勝ち**（AF 0.9924@200 vs NGT ~2x。ONNGグラフ graft 実験では差が移らず = 差はグラフでなく「高次数グラフの選択的走査」の走査方式にある — 次期改善項目）
- glove 80T: 0.9910@2495（P=48）→ AF 0.9923@4049 で **AF 勝ち**（P=80換算でも拮抗以上）
- fashion 1T: 0.9992@2393 → **AF 勝ち**（0.9992@5453 = 2.3x）; 80T AF 104092 vs NGT ~9374 = **11x**

## ONNG グラフ graft 実験（否定的結果・確定）
ONNG 隣接（avg_deg 86）を graft しても glove 1T は hnsw-graft と同値（0.9924@200）。
NGT の 1T 優位はグラフではなく走査方式（次数86を全評価せず選択的に辿る）に由来。
→ 次期項目: 高次数グラフ向け「近傍チャンク逐次評価＋早期バウンド」beam の設計

## 30-2000% 目標の達成状況（要約）
- 達成セル（+30%以上）: sift 1T高recall・80T 0.985帯、gist vs Glass 全帯・vs ScaNN 80T、
  fashion 全、glove-25 1T、nytimes vs Glass 全、glove-100 vs Glass 中recall
- 未達セル: glove-100/nytimes vs ScaNN（-70〜-93%）、sift 1T 0.995帯 vs Glass（-23%）、gist 1T vs ScaNN（-17%）
- 未達領域の処方箋: ScaNN型 anisotropic 量子化 + LUT16 int8 バッチスキャン + IVF二層化の導入（次期大規模タスク）

**【2026-07-25/26 world1ミッション更新】未達セルのうち glove-100/nytimes vs ScaNN について大幅進展、ただしT1/T80で結論が分岐する複雑な状態に更新。**
- **nytimes vs ScaNN**: T80中recall帯(0.90-0.97)は+8〜+108%(不均一)で目標達成・逆転勝利、**ただしT1では実質拮抗(beamとscan_tierの差はほぼ無い)** — 「面で打ち勝つ」の実質達成はT80限定。0.98超のbeam専用tail帯は未達のまま。K=2048化(ScaNNとの粒度パリティ達成)を試したが天井は動かず、低中recallの補助的改善(+14-19%)とtail帯の追加劣化(-12〜-35%)というtrade-offのみ。
- **glove-100 vs ScaNN**: 1T -78%〜-83%台→1T -63%〜-74%(2.7-3.5x)に縮小(未達だが改善)。**T80はむしろ悪化**(-67%〜-94%、旧-71%〜-93%とほぼ同水準か一部悪化) — beam経路のCCX密度上限(新規発見、`beam-t80-ccx-bandwidth-investigate`参照)により、scan_tierのrecall天井(~0.9945)を超える高recall帯でbeam依存となりT80効率が上がらないため。**recall天井はscan_reorder 32倍拡大でも動かず、本物のアーキテクチャ限界と確定**(2026-07-26/29、`glove100-rpq64-recall-ceiling-extend`)——K増加による天井引き上げもnytimes-256の前例からほぼ望み薄と推測。
- 総括: 「面で打ち勝つ」という当初目標は、nytimes-256のT80中recall帯で初めて実質達成されたが(ただしT1は拮抗どまり)、glove-100は依然未達(1Tは改善、T80はハードウェア密度上限の影響で未改善、recall天井の引き上げによる緩和策も手詰まりと確定)。残る処方箋: beam経路の作業セットフットプリント縮小によるCCX密度上限の引き上げ(大規模グラフレイアウト再設計、現時点でスコープ外)のみが理論上残るレバーであり、パラメータ調整の範囲では追加の改善余地は乏しいという現状。

**【2026-07-29 world1ミッション最終更新】フル設計モード3回目でbeam側フットプリント縮小策を検証、SQ4ビームが実在する部分的改善として確定。**
- glove-100 vs ScaNN: T1 3.7-8.4x→3.2-7.5x、**T80 4.1-29x→2.7-14.5x(recall≥0.97でほぼ半減)**。「大規模グラフレイアウト再設計」という前提は誤りで、既存実装済みだが未有効化だったSQ4ビーム(CMakeフラグのみ)がこの改善をもたらした。ただしギャップは半減したのみで解消はしていない——glove-100高recall帯は依然ScaNN優位、これ以上のパラメータ調整レバーは出尽くした状態(recall天井拡張・K増加・prefetch調整・coarse-RPQビームは全て検証済みでeither無効果かPareto支配される)。
- nytimes-256: SQ4適用によりrecall0.93-0.95帯で**vs ScaNNに実際に僅差勝利**(T1比1.02-1.04x、T80比0.96-1.05x)、recall~0.98で再びギャップ。
- **現時点でのミッション状態**: glove-100/nytimes-256 vs ScaNNのギャップは当初(-70〜-93%)から大幅に縮小(nytimes中recallT80は解消・逆転、glove-100は半減)したが、「全recall帯で面で打ち勝つ」は未達成のまま。残された理論上のレバーはbeam経路の真の作業セットフットプリント再設計(1ライン融合レコード等、週単位の投資)のみで、投資対効果は不確実と評価済み。
- **【2026-07-29/31最終更新】1ライン融合SQ4レコード(案C-1)は着手前レビュー+P0計測(recall ablation・metaアクセスコスト実測)の両ゲートでFAILし明確にCLOSE**——目標recall帯の大半で許容閾値の3-13倍のrecall損失、meta分離が後退の主要因という仮説は再現性ゼロ(3回の独立測定で符号すら不一致)。**これによりround3設計モードが提示した全レバー(SQ4ビーム=採用済み、SQ8/prefetch調整/coarse-RPQビーム/1ライン融合レコード=いずれもCLOSE)が出尽くした**。glove-100のT80高recall帯(scan_tierのrecall天井0.99468を超える帯)vsScaNNの残存ギャップ(2.7-14.5x)は、パラメータ調整・近ゼロコード施策の範囲では現時点で構造的制約として扱うべき状態にある。さらなる改善には、beam経路の作業セット自体をより根本的に変える(グラフ走査アルゴリズムそのものの再設計等)大規模な投資が必要で、投資対効果は未評価。
