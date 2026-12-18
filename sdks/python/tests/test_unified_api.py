import shutil
import numpy as np
import arcflare
import arcflare_ext


def test_unified_dense_metrics_and_save_load():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((350, 48), dtype=np.float32)

    for metric in ("l2", "cosine", "ip"):
        idx = arcflare.Index(dimension=48, metric=metric, m=16, ef_construction=100)
        idx.build(X)
        assert len(idx) == 350

        res = idx.search(X[0], k=5, ef=64)
        assert res.shape == (5,)
        assert int(res[0]) == 0

        bres = idx.search_batch(X[:4], k=5, ef=64)
        assert bres.shape == (4, 5)
        assert int(bres[2, 0]) == 2

        out = np.empty(5, dtype=np.int64)
        idx.set_search_config(k=5, ef=64)
        idx.prepare_query(X[3], out)
        idx.run_prepared_query()
        assert int(out[0]) == 3

    # Save / load + dynamic insert / remove
    idx = arcflare.Index(
        arcflare.Config(
            dimension=48,
            metric="l2",
            m=16,
            ef_construction=100,
            advanced=arcflare.AdvancedConfig(n_threads=1),
        )
    ).build(X)
    new_id = idx.insert(X[0])
    assert new_id == 350
    assert idx.remove(new_id)

    save_dir = "/tmp/af_py_unified_dense"
    shutil.rmtree(save_dir, ignore_errors=True)
    idx.save(save_dir)
    loaded = arcflare.Index.load(save_dir)
    assert len(loaded) >= 350
    assert int(loaded.search(X[1], k=5, ef=64)[0]) == 1
    shutil.rmtree(save_dir, ignore_errors=True)


def test_unified_uint8_and_ood():
    rng = np.random.default_rng(7)
    X_u8 = rng.integers(0, 256, size=(300, 32), dtype=np.uint8)
    idx = arcflare.Index(dimension=32, metric="l2", m=16, ef_construction=100).build(X_u8)
    assert len(idx) == 300

    X_f32 = rng.standard_normal((300, 32), dtype=np.float32)
    nbrs = rng.integers(0, 300, size=(30, 8), dtype=np.int32)
    idx_ood = arcflare.Index(
        dimension=32, metric="ip", m=16, quantization="perdim_sq8"
    ).build_ood(X_f32, X_f32[:30], nbrs)
    assert int(idx_ood.search(X_f32[4], k=5, ef=64)[0]) == 4


def test_unified_hamming():
    rng = np.random.default_rng(99)
    X = rng.integers(0, 256, size=(300, 32), dtype=np.uint8)
    idx = arcflare.Index(dimension=256, metric="hamming", m=16, ef_construction=100).build(X)
    assert len(idx) == 300
    res = idx.search(X[7], k=5, ef=64)
    assert int(res[0]) == 7

    bres = idx.search_batch(X[:3], k=5, ef=64)
    assert int(bres[1, 0]) == 1

    out = np.empty(5, dtype=np.int64)
    idx.set_search_config(k=5, ef=64)
    idx.prepare_query(X[9], out)
    idx.run_prepared_query()
    assert int(out[0]) == 9


def test_legacy_arcflare_ext_intact():
    assert hasattr(arcflare_ext, "ArcFlare")
    assert hasattr(arcflare_ext, "BinaryArcFlare")
    assert hasattr(arcflare_ext, "SetIndex")
