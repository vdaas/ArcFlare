use arcflare::{Config, Index, Metric, SearchConfig};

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

    let cfg = Config::new(dim, Metric::Cosine);
    let index = Index::new(&cfg)?;
    index.build(&data)?;

    let hits = index.query(&data[..dim], &SearchConfig::new(10, 64))?;
    println!(
        "rust quickstart top-1 id={} dist={:.4}",
        hits[0].id, hits[0].distance
    );

    // Unified Hamming example
    let bits = 256usize;
    let row_bytes = bits / 8;
    let mut bin_data = vec![0u8; n * row_bytes];
    for b in &mut bin_data {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (state >> 56) as u8;
    }
    let b_idx = Index::new(&Config::new(bits, Metric::Hamming))?;
    b_idx.build_binary(&bin_data)?;
    let bhits = b_idx.query_binary(
        &bin_data[4 * row_bytes..5 * row_bytes],
        &SearchConfig::new(5, 64),
    )?;
    println!(
        "rust hamming top-1 id={} dist={:.0}",
        bhits[0].id, bhits[0].distance
    );
    Ok(())
}
