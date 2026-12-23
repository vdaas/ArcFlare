"""AdvancedConfig, OOD adaptation (build_ood), dynamic insert/remove, and save/load."""

from pathlib import Path
import tempfile
import numpy as np
import arcflare


def main() -> None:
    rng = np.random.default_rng(123)
    X = rng.standard_normal((1000, 64), dtype=np.float32)
    X_learn = rng.standard_normal((50, 64), dtype=np.float32)
    learn_nbrs = rng.integers(0, 1000, size=(50, 16), dtype=np.int32)

    cfg = arcflare.Config(
        dimension=64,
        metric="ip",
        m=24,
        ef_construction=200,
        quantization="perdim_sq8",
        advanced=arcflare.AdvancedConfig(alpha=1.1),
    )
    with arcflare.Index(cfg).build_ood(X, X_learn, learn_nbrs) as index:
        new_id = index.insert(X[0])
        index.remove(new_id)

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_dir = Path(tmp_dir) / "ood_idx"
            index.save(save_dir)
            loaded = arcflare.Index.load(save_dir)

            sc = arcflare.SearchConfig(
                k=5,
                ef=100,
                advanced=arcflare.AdvancedSearchConfig(term_eps=0.05),
            )
            hits = loaded.search(X[3], config=sc)
            print(f"ood/loaded top-1={hits[0]} size={len(loaded)}")


if __name__ == "__main__":
    main()
