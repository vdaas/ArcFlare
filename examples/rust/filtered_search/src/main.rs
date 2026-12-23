use arcflare::{BitsetFilter, Config, Filter, Index, Metric, SearchConfig};

fn main() -> arcflare::Result<()> {
    let n = 500usize;
    let dim = 64usize;
    let mut data = vec![0.0f32; n * dim];
    let mut state: u64 = 42;
    for v in &mut data {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *v = ((state >> 33) as f32) * 1e-9;
    }

    let idx = Index::new(&Config::new(dim, Metric::L2))?;
    idx.build(&data)?;

    let sc = SearchConfig::new(5, 64);

    // 1. String & numeric attribute Filter AST
    for i in 0..n {
        let env = if i % 2 == 0 { "prod" } else { "dev" };
        idx.set_attr_str(i as u32, "env", env)?;
        idx.set_attr_double(i as u32, "score", i as f64)?;
    }
    let expr = Filter::eq("env", "prod") & Filter::between("score", 100.0, 400.0);
    let ast_hits = idx.query_with_filter(&data[..dim], &expr, &sc)?;
    if let Some(top) = ast_hits.first() {
        println!(
            "rust filtered_search (AST) top-1 id={} dist={:.4}",
            top.id, top.distance
        );
    }

    // 2. External bitset filter
    let mut bitset = vec![0u64; (n + 63) / 64];
    for i in (0..n).step_by(2) {
        bitset[i >> 6] |= 1u64 << (i & 63);
    }
    let filter = BitsetFilter::new(&bitset, n);

    let hits = idx.query_filtered(&data[..dim], &filter, &sc)?;
    if let Some(top) = hits.first() {
        println!(
            "rust filtered_search (bitset) top-1 id={} dist={:.4}",
            top.id, top.distance
        );
    }

    let batch_hits = idx.query_batch_filtered(&data[..2 * dim], 2, &filter, &sc)?;
    println!(
        "rust batch_filtered queries={} q0_top1={}",
        batch_hits.len(),
        batch_hits[0][0].id
    );
    Ok(())
}
