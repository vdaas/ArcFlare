use arcflare::{AdvancedConfig, Config, Index, Metric, ReorderMode, SearchConfig};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn make_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n * dim).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
}

#[test]
fn test_build_search_save_load() {
    const DIM: usize = 32;
    const N: usize = 200;
    const K: usize = 10;

    let data = make_data(N, DIM, 42);
    let mut adv = AdvancedConfig::default();
    adv.n_threads = 1;
    let cfg = Config::new(DIM, Metric::L2)
        .m(16)
        .ef_construction(100)
        .advanced(adv);
    let idx = Index::new(&cfg).unwrap();
    idx.build(&data).unwrap();
    assert_eq!(idx.size(), N);

    let sc = SearchConfig::new(K, 64);
    let results = idx.query(&data[..DIM], &sc).unwrap();
    assert_eq!(results.len(), K);
    assert_eq!(results[0].id, 0, "exact match should be top-1");
    assert!(results[0].distance < 1.0);

    let dir = std::env::temp_dir().join(format!(
        "arcflare_rust_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ));
    idx.save(&dir).unwrap();

    let idx2 = Index::load(&dir).unwrap();
    assert_eq!(idx2.size(), N);
    let results2 = idx2.query(&data[..DIM], &sc).unwrap();
    assert_eq!(results2[0].id, results[0].id);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn test_search_batch_and_into() {
    const DIM: usize = 32;
    const N: usize = 200;
    const NQ: usize = 5;
    const K: usize = 10;

    let data = make_data(N, DIM, 1);
    let mut adv = AdvancedConfig::default();
    adv.n_threads = 1;
    let cfg = Config::new(DIM, Metric::L2)
        .m(16)
        .ef_construction(100)
        .advanced(adv);
    let idx = Index::new(&cfg).unwrap();
    idx.build(&data).unwrap();

    let sc = SearchConfig::new(K, 64).n_threads(1);
    let results = idx.query_batch(&data[..NQ * DIM], NQ, &sc).unwrap();
    assert_eq!(results.len(), NQ);
    for (qi, row) in results.iter().enumerate() {
        assert_eq!(row[0].id, qi as u32);
    }

    let mut ids_out = vec![0u32; NQ * K];
    let mut dists_out = vec![0.0f32; NQ * K];
    idx.query_batch_into(&data[..NQ * DIM], NQ, &sc, &mut ids_out, &mut dists_out)
        .unwrap();
    for qi in 0..NQ {
        assert_eq!(ids_out[qi * K], qi as u32);
    }
}

#[test]
fn test_ood_u8_and_remove() {
    const DIM: usize = 32;
    const N: usize = 200;

    let u8_data: Vec<u8> = (0..N * DIM).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let learn: Vec<f32> = u8_data[..16 * DIM].iter().map(|&v| v as f32).collect();
    let nbrs: Vec<i32> = (0..16 * 4).map(|i| (i % N) as i32).collect();

    let mut adv = AdvancedConfig::default();
    adv.n_threads = 1;
    adv.reorder_mode = ReorderMode::Bfs;
    let cfg = Config::new(DIM, Metric::L2)
        .m(16)
        .ef_construction(80)
        .advanced(adv);
    let idx = Index::new(&cfg).unwrap();
    idx.build_ood_u8(&u8_data, &learn, &nbrs, 4).unwrap();
    assert_eq!(idx.size(), N);

    idx.remove(0).unwrap();
    assert_eq!(idx.size(), N - 1);
}

#[test]
fn test_update_and_flush() {
    const DIM: usize = 32;
    const N: usize = 200;

    let data = make_data(N, DIM, 7);
    let mut adv = AdvancedConfig::default();
    adv.n_threads = 1;
    let cfg = Config::new(DIM, Metric::L2)
        .m(16)
        .ef_construction(80)
        .advanced(adv);
    let idx = Index::new(&cfg).unwrap();
    idx.build(&data).unwrap();

    let new_vec = vec![5.0f32; DIM];
    idx.update(5, &new_vec).unwrap();
    assert!(idx.update(999_999, &new_vec).is_err());

    let dir = std::env::temp_dir().join(format!(
        "arcflare_rust_flush_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ));
    idx.flush_to(&dir).unwrap();
    let idx2 = Index::load(&dir).unwrap();
    let sc = SearchConfig::new(5, 64);
    let hits = idx2.query(&new_vec, &sc).unwrap();
    assert_eq!(hits[0].id, 5);
    std::fs::remove_dir_all(&dir).ok();
}
