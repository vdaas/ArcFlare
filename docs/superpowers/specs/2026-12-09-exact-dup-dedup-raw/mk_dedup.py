#!/usr/bin/env python3
"""mk_dedup.py <in.hdf5> <out_distinct.hdf5> <out_map.bin>
Byte-exact duplicate rows of `train` are collapsed (first occurrence kept, original order).
map.bin (little endian): u32 n_orig, u32 n_dist, u32 offsets[n_dist+1], u32 members[n_orig]
(members of distinct row i = members[offsets[i]:offsets[i+1]], ascending original ids, first = representative).
"""
import sys
import numpy as np
import h5py

src, dst, mp = sys.argv[1:4]
with h5py.File(src, "r") as f:
    train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
n, d = train.shape
v = train.view(np.dtype((np.void, d * 4))).ravel()
uniq, first, inv, cnt = np.unique(v, return_index=True, return_inverse=True, return_counts=True)
# order distinct rows by first occurrence
order = np.argsort(first, kind="stable")
rank = np.empty_like(order)
rank[order] = np.arange(len(order))
gid = rank[inv.ravel()]  # distinct id of each original row
nd = len(order)
cnts = np.bincount(gid, minlength=nd).astype(np.uint32)
offs = np.zeros(nd + 1, dtype=np.uint32)
offs[1:] = np.cumsum(cnts)
members = np.argsort(gid, kind="stable").astype(np.uint32)  # ascending orig id within group
rep = first[order]
assert np.all(members[offs[:-1]] == rep)
with open(mp, "wb") as fo:
    np.array([n, nd], dtype=np.uint32).tofile(fo)
    offs.tofile(fo)
    members.tofile(fo)
print(f"n={n} distinct={nd} dup_rows={n - nd} ({100.0 * (n - nd) / n:.3f}%) max_group={cnts.max()}")
with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
    for k, v_ in fi.attrs.items():
        fo.attrs[k] = v_
    for k in fi.keys():
        if k == "train":
            fo.create_dataset("train", data=train[rep])
        else:
            fi.copy(k, fo)
