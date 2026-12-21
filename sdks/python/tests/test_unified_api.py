import shutil
import numpy as np
import pytest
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

    nbrs = rng.integers(0, 300, size=(30, 8), dtype=np.int32)
    idx_ood_u8 = arcflare.Index(
        dimension=32,
        metric="l2",
        m=16,
        ef_construction=80,
        advanced=arcflare.AdvancedConfig(n_threads=1, reorder_mode="bfs"),
    ).build_ood(X_u8, X_u8[:30].astype(np.float32), nbrs)
    assert int(idx_ood_u8.search(X_u8[5].astype(np.float32), k=5, ef=64)[0]) == 5

    X_f32 = rng.standard_normal((300, 32), dtype=np.float32)
    idx_ood = arcflare.Index(dimension=32, metric="ip", m=16, quantization="perdim_sq8").build_ood(
        X_f32, X_f32[:30], nbrs
    )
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


def test_legacy_python_bindings_removed():
    assert not hasattr(arcflare_ext, "ArcFlare")
    assert not hasattr(arcflare_ext, "BinaryArcFlare")
    assert hasattr(arcflare_ext, "UnifiedIndex")
    assert hasattr(arcflare_ext, "SetIndex")


def test_unified_zero_alloc_batch_and_into():
    rng = np.random.default_rng(123)
    for metric in ("l2", "ip"):
        X = rng.standard_normal((320, 32), dtype=np.float32)
        idx = arcflare.Index(
            dimension=32,
            metric=metric,
            m=16,
            ef_construction=100,
            advanced=arcflare.AdvancedConfig(n_threads=1),
        ).build(X)
        idx.set_search_config(k=5, ef=64)

        out1 = np.empty(5, dtype=np.int64)
        idx.search_into(X[4], out1)
        assert int(out1[0]) == 4

        out1_kw = np.empty(5, dtype=np.int64)
        ret = idx.search(X[4], k=5, ef=64, out=out1_kw)
        assert ret is out1_kw and int(out1_kw[0]) == 4

        bout = np.empty((16, 5), dtype=np.int64)
        idx.prepare_batch_query(X[:16], bout)
        idx.run_batch_query()
        assert all(int(bout[i, 0]) == i for i in range(16))

        bout2 = np.empty((8, 5), dtype=np.int64)
        ret_b = idx.search_batch(X[:8], k=5, ef=64, out=bout2)
        assert ret_b is bout2 and all(int(bout2[i, 0]) == i for i in range(8))
        idx.clear_prepared()

    Xb = rng.integers(0, 256, size=(250, 16), dtype=np.uint8)
    bidx = arcflare.Index(dimension=128, metric="hamming", m=16, ef_construction=100).build(Xb)
    bidx.set_search_config(k=5, ef=64)
    hb_out = np.empty((10, 5), dtype=np.int64)
    bidx.prepare_batch_query(Xb[:10], hb_out)
    bidx.run_batch_query()
    assert all(int(hb_out[i, 0]) == i for i in range(10))
    bidx.clear_prepared()


def test_unified_rabitq_options(tmp_path):
    rng = np.random.default_rng(7)
    X = rng.standard_normal((320, 128), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    for qmode in ("rabitq1", "rabitq4"):
        idx = arcflare.Index(
            dimension=128,
            metric="cosine",
            m=16,
            ef_construction=100,
            quantization=qmode,
            advanced=arcflare.AdvancedConfig(n_threads=2),
        ).build(X)
        res = idx.search(X[5], k=5, ef=64)
        assert int(res[0]) == 5
        bres = idx.search_batch(X[:8], k=5, ef=64)
        assert all(int(bres[i, 0]) == i for i in range(8))

        p = tmp_path / f"rbq_{qmode}"
        idx.save(str(p))
        loaded = arcflare.Index.load(str(p))
        assert int(loaded.search(X[5], k=5, ef=64)[0]) == 5


def test_unified_search_preserves_set_search_config_and_guards_prepared():
    rng = np.random.default_rng(77)
    X = rng.random((200, 32), dtype=np.float32)
    idx = arcflare.Index(dimension=32, metric="l2", m=16, ef_construction=100).build(X)

    with pytest.raises(RuntimeError):
        idx.run_prepared_query()

    idx.set_search_config(
        arcflare.SearchConfig(
            k=5,
            ef=80,
            advanced=arcflare.AdvancedSearchConfig(rerank_n=64),
        )
    )
    # Per-call k override must not wipe ef/rerank_n on subsequent calls
    r1 = idx.search(X[0], k=3)
    assert r1.shape == (3,)
    rb = idx.search_batch(X[:4], k=3)
    assert rb.shape == (4, 3)

    out = np.empty(5, dtype=np.int64)
    idx.prepare_query(X[0], out)
    idx.run_prepared_query()
    assert int(out[0]) == 0
    idx.clear_prepared()
    with pytest.raises(RuntimeError):
        idx.run_prepared_query()
