"""Unified binary Hamming example using arcflare.Index(metric='hamming')."""

import numpy as np
import arcflare


def main() -> None:
    rng = np.random.default_rng(7)
    bits = 512
    X = rng.integers(0, 256, size=(2000, bits // 8), dtype=np.uint8)

    index = arcflare.Index(dimension=bits, metric="hamming", m=24, ef_construction=200)
    index.build(X)

    hits = index.search(X[5], k=10, ef=100)
    print(f"hamming top-1={hits[0]} (expected 5)")


if __name__ == "__main__":
    main()
