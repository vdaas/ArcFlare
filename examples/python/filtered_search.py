import numpy as np
import arcflare


def main() -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((1000, 32), dtype=np.float32)

    idx = arcflare.Index(dimension=32, metric="l2", m=16, ef_construction=100).build(X)

    # 1) String & numeric attribute Filter AST
    for i in range(1000):
        idx.set_attrs(i, {"env": "prod" if (i % 2 == 0) else "dev", "score": float(i)})

    expr = arcflare.Filter.eq("env", "prod") & arcflare.Filter.between("score", 100.0, 400.0)
    ast_ids = idx.search(X[0], filter=expr, k=5, ef=64)
    print("Filtered top-5 (string/numeric AST):", ast_ids)

    # 2) Boolean mask: keep even IDs only
    mask = (np.arange(1000) % 2) == 0
    ids = idx.search(X[0], mask=mask, k=5, ef=64)
    print("Filtered top-5 (bool mask):", ids)

    # 3) Pre-packed uint64 bitset for batch queries
    words = np.zeros((1000 + 63) // 64, dtype=np.uint64)
    for i in range(0, 1000, 10):
        words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    batch_ids = idx.search_batch(X[:4], bitset=words, n_bits=1000, k=5, ef=64)
    print("Batch filtered shape:", batch_ids.shape)


if __name__ == "__main__":
    main()
