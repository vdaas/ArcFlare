#!/usr/bin/env python3
"""Write a small ANN-Benchmarks-layout HDF5 file (train/test/neighbors/distances, L2).

Fixture for the README CLI quick start (see scripts/run_doc_code.py). Needs numpy and h5py.
Usage: make_ann_hdf5.py OUT.hdf5
"""

import sys

import h5py
import numpy as np

N, NQ, DIM, K = 3000, 100, 32, 100

rng = np.random.default_rng(7)
train = rng.standard_normal((N, DIM), dtype=np.float32)
test = rng.standard_normal((NQ, DIM), dtype=np.float32)
d2 = (test**2).sum(1)[:, None] - 2.0 * test @ train.T + (train**2).sum(1)[None, :]
order = np.argsort(d2, axis=1)[:, :K].astype(np.int32)
dist = np.sqrt(np.maximum(np.take_along_axis(d2, order, axis=1), 0.0)).astype(np.float32)

with h5py.File(sys.argv[1], "w") as f:
    f.create_dataset("train", data=train)
    f.create_dataset("test", data=test)
    f.create_dataset("neighbors", data=order)
    f.create_dataset("distances", data=dist)
