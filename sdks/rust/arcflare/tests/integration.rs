use arcflare::{Index, SearchParamsBuilder, SearchResult};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn make_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n * dim).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
}

#[test]
fn test_build_search_save_load() {
    const DIM: i32 = 32;
    const N: usize = 200;
    const K: i32 = 10;

    let data = make_data(N, DIM as usize, 42);

    let idx = Index::new(DIM, 1.2, 32, false, 64, 4, 16).unwrap();
    idx.build_from_data(&data, N as i32, 1, 0).unwrap();
    idx.build_multi_tier(0).unwrap();

    assert_eq!(idx.size(), N);

    let params = SearchParamsBuilder::new().k(K).build();
    let results = idx.search(&data[..DIM as usize], &params).unwrap();

    assert_eq!(results.len(), K as usize);
    // top-1 は挿入済みの ID 0 であるべき
    assert_eq!(results[0].id, 0, "exact match should be top-1");
    // fp16 量子化により自己距離は 0 にならないが十分小さいはず
    assert!(
        results[0].distance < 1.0,
        "self-distance should be < 1.0, got {}",
        results[0].distance
    );

    // save / load
    let dir = format!(
        "/tmp/arcflare_rust_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    );
    idx.save(&dir).unwrap();

    let idx2 = Index::load(&dir).unwrap();
    assert_eq!(idx2.size(), N);

    let results2 = idx2.search(&data[..DIM as usize], &params).unwrap();
    assert_eq!(results2[0].id, results[0].id);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn test_search_batch() {
    const DIM: i32 = 32;
    const N: usize = 200;
    const NQ: i32 = 5;
    const K: i32 = 10;

    let data = make_data(N, DIM as usize, 1);
    let idx = Index::new(DIM, 1.2, 32, false, 64, 4, 16).unwrap();
    idx.build_from_data(&data, N as i32, 1, 0).unwrap();
    idx.build_multi_tier(0).unwrap();

    let params = SearchParamsBuilder::new().k(K).build();
    let results = idx
        .search_batch(&data[..NQ as usize * DIM as usize], NQ, 1, &params)
        .unwrap();

    assert_eq!(results.len(), NQ as usize * K as usize);
    // 各クエリの top-1 が対応するインデックスであることを確認
    for qi in 0..NQ as usize {
        assert_eq!(
            results[qi * K as usize].id,
            qi as u32,
            "query {} top-1 should be id {}, got {}",
            qi,
            qi,
            results[qi * K as usize].id
        );
    }
}

#[test]
fn test_search_batch_into() {
    const DIM: i32 = 32;
    const N: usize = 200;
    const NQ: i32 = 3;
    const K: i32 = 5;

    let data = make_data(N, DIM as usize, 7);
    let idx = Index::new(DIM, 1.2, 32, false, 64, 4, 16).unwrap();
    idx.build_from_data(&data, N as i32, 1, 0).unwrap();
    idx.build_multi_tier(0).unwrap();

    let params = SearchParamsBuilder::new().k(K).build();
    // search_batch_into requires a pre-allocated slice of exactly nq * k elements.
    let mut out = vec![
        SearchResult {
            id: 0,
            distance: 0.0
        };
        NQ as usize * K as usize
    ];
    idx.search_batch_into(
        &data[..NQ as usize * DIM as usize],
        NQ,
        1,
        &params,
        &mut out,
    )
    .unwrap();
    assert_eq!(out.len(), NQ as usize * K as usize);
    assert!(out[0].id < N as u32, "top-1 id should be a valid index");
}

#[test]
fn test_remove_and_compact() {
    const DIM: i32 = 32;
    const N: usize = 200;

    let data = make_data(N, DIM as usize, 99);
    let idx = Index::new(DIM, 1.2, 32, false, 64, 4, 16).unwrap();
    idx.build_from_data(&data, N as i32, 1, 0).unwrap();
    idx.build_multi_tier(0).unwrap();

    idx.remove(0).unwrap();
    idx.compact_tombstones().unwrap();
    assert_eq!(idx.size(), N - 1);
}
