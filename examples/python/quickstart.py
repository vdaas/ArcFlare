"""Fastest-path Python quickstart: batch search + zero-overhead prepared-query loop."""

import numpy as np
import arcflare


def main() -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((2000, 128), dtype=np.float32)
    Q = rng.standard_normal((16, 128), dtype=np.float32)

    # 1) Simple Config + fastest default SQ4U build
    index = arcflare.Index(dimension=128, metric="cosine", m=24, ef_construction=200)
    index.build(X)

    # 2) Single query & parallel batch search
    top10 = index.search(X[0], k=10, ef=64)
    batch_top10 = index.search_batch(Q, k=10, ef=64)
    print(f"single top-1={top10[0]}, batch shape={batch_top10.shape}")

    # 3) Zero-overhead prepared-query hot loop (reuses pre-allocated output buffer)
    out = np.empty(10, dtype=np.int64)
    index.set_search_config(k=10, ef=64)
    for i in range(len(Q)):
        index.prepare_query(Q[i], out)
        index.run_prepared_query()
    print(f"prepared last top-1={out[0]}")


if __name__ == "__main__":
    main()
