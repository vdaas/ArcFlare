"""SetIndex.search() must reject non-int64 query dtypes instead of silently truncating them.

Plain script (no pytest in the ann-benchmarks venv):
    PYTHONPATH=<dir containing arcflare_ext*.so> python test_set_index_dtype.py
"""

import numpy as np
import arcflare_ext as ae

rows = [
    np.array(sorted({(i * 7 + j * 3) % 50 for j in range(8)}), dtype=np.uint32) for i in range(200)
]
off = np.zeros(len(rows) + 1, dtype=np.uint64)
off[1:] = np.cumsum([len(r) for r in rows])
idx = ae.SetIndex(R=8, nn_k=8)
idx.build(off, np.concatenate(rows).astype(np.uint32))

q = np.array([1, 4, 7, 10], dtype=np.int64)
ids = idx.search(q, 5)
assert ids.dtype == np.int64 and len(ids) == 5, ids

for dt in (np.float64, np.float32, np.uint32, np.int32):
    try:
        idx.search(q.astype(dt), 5)
    except TypeError:
        continue
    raise AssertionError(f"search() accepted dtype {np.dtype(dt)} instead of raising TypeError")

# the original bug: q + 0.7 used to truncate back to q
try:
    idx.search(q + 0.7, 5)
except TypeError:
    pass
else:
    raise AssertionError("float64 query q+0.7 was silently truncated")

# int64 stays accepted, including a non-contiguous view being rejected cleanly or accepted
assert list(idx.search(q, 5)) == list(ids)
print("OK")
