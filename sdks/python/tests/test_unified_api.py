import shutil
import numpy as np
import pytest
import arcflare
import arcflare_ext


def test_unified_dense_metrics_and_save_load(tmp_path):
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

    save_dir = tmp_path / "af_py_unified_dense"
    idx.save(save_dir)
    loaded = arcflare.Index.load(save_dir)
    assert len(loaded) >= 350
    assert int(loaded.search(X[1], k=5, ef=64)[0]) == 1
    assert "dimension=48" in repr(loaded)
    with loaded as ctx_idx:
        assert int(ctx_idx.search(X[1], k=5, ef=64)[0]) == 1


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
    for qmode in ("rabitqfs",):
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


def test_unified_filtered_search():
    rng = np.random.default_rng(2026)
    X = rng.standard_normal((500, 32), dtype=np.float32)
    idx = arcflare.Index(dimension=32, metric="l2", m=16, ef_construction=100).build(X)

    # Boolean mask (even IDs only)
    mask = (np.arange(500) % 2) == 0
    r_mask = idx.search_filtered(X[0], mask=mask, k=10, ef=64)
    assert r_mask.shape == (10,)
    assert np.all((r_mask % 2) == 0)

    # ID list
    allow_ids = np.array([3, 17, 42, 99, 250, 411], dtype=np.uint32)
    r_ids = idx.search_filtered(X[1], ids=allow_ids, k=5, ef=64)
    assert r_ids.shape == (5,)
    assert set(map(int, r_ids)).issubset(set(map(int, allow_ids)))

    # Shared bitset batch
    words = np.zeros((500 + 63) // 64, dtype=np.uint64)
    for i in range(0, 500, 5):
        words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    # Unified search() / search_batch() with filter kwargs
    r_unified = idx.search(X[0], mask=mask, k=10, ef=64)
    assert r_unified.shape == (10,) and np.all((r_unified % 2) == 0)

    r_ids_unified = idx.search(X[1], ids=allow_ids, k=5, ef=64)
    assert r_ids_unified.shape == (5,)
    assert set(map(int, r_ids_unified)).issubset(set(map(int, allow_ids)))

    rb = idx.search_batch(X[:4], bitset=words, n_bits=500, k=5, ef=64)
    assert rb.shape == (4, 5)
    assert np.all((rb % 5) == 0)

    # Parallel batch insert
    extra = rng.standard_normal((100, 32), dtype=np.float32)
    idx.insert_batch(extra, n_threads=2)
    assert len(idx) == 600
    assert int(idx.search(extra[0], k=5, ef=64)[0]) == 500


def test_unified_attribute_filter_ast():
    rng = np.random.default_rng(2027)
    X = rng.standard_normal((400, 32), dtype=np.float32)
    idx = arcflare.Index(dimension=32, metric="l2", m=16, ef_construction=100).build(X)

    for i in range(400):
        idx.set_attrs(
            i,
            {
                "env": "prod" if (i % 2 == 0) else "dev",
                "tenant": i % 5,
                "score": float(i),
            },
        )

    expr = (
        arcflare.Filter.eq("env", "prod")
        & arcflare.Filter.between("score", 40.0, 240.0)
        & ~arcflare.Filter.in_("tenant", [4])
    )
    hits = idx.search(X[0], filter=expr, k=5, ef=64)
    assert hits.shape == (5,)
    for vid in hits:
        assert vid % 2 == 0
        assert 40 <= vid <= 240
        assert (vid % 5) != 4

    bhits = idx.search_batch(X[:3], filter=expr, k=5, ef=64)
    assert bhits.shape == (3, 5)
    for row in bhits:
        for vid in row:
            assert vid % 2 == 0
            assert 40 <= vid <= 240
            assert (vid % 5) != 4


def test_unified_hamming_filtered_parity():
    rng = np.random.default_rng(2028)
    Xb = rng.integers(0, 256, size=(300, 16), dtype=np.uint8)
    bidx = arcflare.Index(dimension=128, metric="hamming", m=16, ef_construction=100).build(Xb)

    for i in range(300):
        bidx.set_attr(i, "tag", "even" if (i % 2 == 0) else "odd")

    mask = (np.arange(300) % 2) == 0
    assert np.all((bidx.search(Xb[0], mask=mask, k=5, ef=64) % 2) == 0)

    allow_ids = np.array([2, 10, 24, 88, 120, 200], dtype=np.uint32)
    r_ids = bidx.search(Xb[0], ids=allow_ids, k=5, ef=64)
    assert set(map(int, r_ids)).issubset(set(map(int, allow_ids)))

    words = np.zeros((300 + 63) // 64, dtype=np.uint64)
    for i in range(0, 300, 2):
        words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    assert np.all((bidx.search(Xb[0], bitset=words, n_bits=300, k=5, ef=64) % 2) == 0)
    assert np.all((bidx.search_batch(Xb[:3], bitset=words, n_bits=300, k=5, ef=64) % 2) == 0)

    expr = arcflare.Filter.eq("tag", "even")
    assert np.all((bidx.search(Xb[0], filter=expr, k=5, ef=64) % 2) == 0)
    assert np.all((bidx.search_batch(Xb[:3], filter=expr, k=5, ef=64) % 2) == 0)


def test_python_sdk_regressions(tmp_path):
    rng = np.random.default_rng(77)

    # 1.5 Fresh index insert() + search()
    fresh = arcflare.Index(dimension=16, metric="l2")
    v0 = rng.standard_normal(16, dtype=np.float32)
    assert fresh.insert(v0) == 0
    assert int(fresh.search(v0, k=1, ef=16)[0]) == 0

    # 3.1 Wrong column count rejected on build
    bad_cols = rng.standard_normal((20, 17), dtype=np.float32)
    idx_bad = arcflare.Index(dimension=16, metric="l2")
    with pytest.raises((ValueError, Exception)):
        idx_bad.build(bad_cols)

    # 3.3 Post-build default search uses resolved quantization (doesn't require set_search_config first)
    X = rng.standard_normal((100, 16), dtype=np.float32)
    idx = arcflare.Index(
        dimension=16, metric="l2", m=16, ef_construction=100, quantization="sq4u"
    ).build(X)
    r_def = idx.search(X[0])
    assert r_def.shape == (10,) and int(r_def[0]) == 0

    # 3.2 prepare_batch_query stride > k
    idx.set_search_config(arcflare.SearchConfig(k=1, ef=32))
    out = np.full((2, 2), -99, dtype=np.int64)
    idx.prepare_batch_query(X[:2], out)
    idx.run_batch_query()
    assert int(out[0, 0]) == 0
    assert int(out[1, 0]) == 1
    assert int(out[0, 1]) == -99
    assert int(out[1, 1]) == -99

    # 3.4 load() restores m, ef_construction, quantization
    save_dir = str(tmp_path / "saved_cfg")
    idx.save(save_dir)
    loaded = arcflare.Index.load(save_dir)
    assert loaded.config.m == 16
    assert loaded.config.ef_construction == 100
    assert loaded.config.quantization == arcflare.Quantization.SQ4U


def test_csr_tag_index_batch():
    rng = np.random.default_rng(99)
    N, D = 1000, 32
    X = rng.standard_normal((N, D), dtype=np.float32)
    idx = arcflare.Index(
        dimension=D, metric="l2", m=16, ef_construction=100, quantization="sq4u"
    ).build(X)

    doc_indptr = [0]
    doc_tags = []
    for i in range(N):
        if i % 2 == 0:
            doc_tags.append(0)
        if i % 5 == 0:
            doc_tags.append(1)
        doc_indptr.append(len(doc_tags))
    idx.build_tags(
        np.array(doc_indptr, dtype=np.uint64), np.array(doc_tags, dtype=np.uint32), n_tags=2
    )

    q_indptr = np.array([0, 1, 3], dtype=np.uint64)
    q_tags = np.array([0, 0, 1], dtype=np.uint32)
    hits = idx.search_batch_tags(X[:2], q_indptr, q_tags, k=5, ef=64)
    assert hits.shape == (2, 5)
    assert np.all((hits[0] % 2) == 0)
    assert np.all((hits[1] % 10) == 0)


def test_update_flush_and_tag_persistence(tmp_path):
    rng = np.random.default_rng(123)
    N, D = 250, 32
    X = rng.standard_normal((N, D), dtype=np.float32)
    idx = arcflare.Index(
        dimension=D,
        metric="l2",
        m=16,
        ef_construction=80,
        quantization="sq4u",
        advanced=arcflare.AdvancedConfig(fp32_rerank=True, n_threads=1),
    ).build(X)

    idx.set_attr_str(5, "env", "prod")
    new_vec = np.full(D, 5.0, dtype=np.float32)
    assert idx.update(5, new_vec) is True
    assert idx.update(999999, new_vec) is False

    save_dir = str(tmp_path / "flush_dir")
    idx.flush(save_dir)
    loaded = arcflare.Index.load(save_dir)
    f = arcflare.Filter.eq("env", "prod")
    hits = loaded.search(new_vec, k=5, ef=64, filter=f)
    assert int(hits[0]) == 5

    # Binary update + flush
    B = rng.integers(0, 256, size=(100, 16), dtype=np.uint8)
    bidx = arcflare.Index(dimension=128, metric="hamming", m=16, ef_construction=64).build(B)
    new_b = np.full(16, 0xCC, dtype=np.uint8)
    assert bidx.update(3, new_b) is True
    assert bidx.update(999999, new_b) is False
    bidx.flush()
    assert int(bidx.search(new_b, k=3, ef=64)[0]) == 3
