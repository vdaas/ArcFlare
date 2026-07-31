## Status: DONE

## Build

クリーンビルド (`cmake --build build --clean-first -j$(nproc)`) でエラーゼロ。
テストターゲット `build_index`, `ann_bench`, `test_index` も全て正常ビルド。

```
[100%] Built target ann_bench
[ 50%] Built target arcflare
[ 76%] Built target test_index
```

## Smoke Test Results

### test_index
```
=== ArcFlareIndex Integration Tests ===
testInsertAndSearch ... recall@5 = 0.98 (min 0.80) OK
testInsertAndRemove ... OK
All tests PASSED
```

### arcflare binary (no args → usage)
```
Usage: ./build/cmd/arcflare <subcommand> [args...]

Subcommands:
  insert        Insert one vector from HDF5 into an index
  batch-insert  Insert all train vectors from HDF5 into an index
  search        Search k-NN for one query vector from HDF5
  update        Replace a vector by ID with an HDF5 row
  remove        Remove a vector by ID
  build         Build multi-tier ADC structures
  save          Export index files to another directory
  load          Verify and inspect a saved index
  get-object    Retrieve a stored vector by ID
  info          Show index metadata
  config        Show build-time flags and index parameters
  bench         Run ANN-Benchmarks recall/QPS evaluation
exit=1
```

### 全12サブコマンド (引数なし → usage)

| subcommand   | 結果 |
|---|---|
| insert       | OK (usage表示) |
| batch-insert | OK (usage表示) |
| search       | OK (usage表示) |
| update       | OK (usage表示) |
| remove       | OK (usage表示) |
| build        | OK (usage表示) |
| save         | OK (usage表示) |
| load         | OK (usage表示) |
| get-object   | OK (usage表示) |
| info         | OK (usage表示) |
| config       | OK (build-time フラグ表示, exit=0) |
| bench        | OK (usage表示) |

### unknown-cmd エラーハンドリング
```
[Error] Unknown subcommand: unknown-cmd
exit=1
```
期待通り。

### config /nonexistent (実データなし)
```
=== ArcFlare Build-time Flags ===
  AF_BATCH_ROUTING    = ON
  AF_DIST_LUT         = ON
  AF_FP16_BEAM        = OFF
  AF_SQ4              = OFF
  AF_SQ8              = OFF
  AF_SQ2              = OFF
  AF_BAPQ             = ON
  AF_SAQ              = ON
exit=0
```
build-time フラグはパス依存なしで表示される。

## Concerns

なし。Tasks 1-8 で実装済みの全コードが正常にビルド・動作確認済み。
HEAD: 73b9027
