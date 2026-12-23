import sys, numpy as np, hnswlib
out = sys.argv[1]
rng = np.random.default_rng(7)
n, d = 400, 8
x = rng.standard_normal((n, d)).astype(np.float32)
labels = rng.permutation(n).astype(np.int64)   # labels != internal ids on purpose
p = hnswlib.Index(space='l2', dim=d)
p.init_index(max_elements=n, ef_construction=40, M=4, random_seed=100)
p.set_num_threads(1)
p.add_items(x, labels)
p.save_index(out)
print(hnswlib.__version__ if hasattr(hnswlib,'__version__') else 'n/a')
