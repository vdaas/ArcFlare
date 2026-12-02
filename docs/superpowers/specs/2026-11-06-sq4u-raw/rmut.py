import sys, pathlib
# reviewer (round 4) mutants: exactly-once replacement in a scratch copy
root = pathlib.Path(sys.argv[1]); name = sys.argv[2]
IDX = "src/Index.cpp"; HDR = "include/arcflare/Index.hpp"; K = "include/arcflare/Sq4u.hpp"
M = {
 # sidecar load: step validity check removed (corrupt step accepted)
 "load_nostep": [(IDX, '            else if (!(step > 0.f) || !std::isfinite(step)) bad("step");\n', '')],
 # loadMultiTier keeps a pre-existing store when the dir has no sidecar
 "load_noclear0": [(IDX, "    clearSQ4U();\n    {\n        const std::string path = dir + \"/mt_sq4u.bin\";", "    {\n        const std::string path = dir + \"/mt_sq4u.bin\";")],
 # sq4u beam does not mark visited
 "beam_nomark": [(IDX, "                    if (is_visited(u)) continue;\n                    mark_visited(u);\n                    u_batch[u_bcnt++] = u;",
                       "                    if (is_visited(u)) continue;\n                    u_batch[u_bcnt++] = u;")],
 # tail drops the <8 remainder (marked visited, never inserted)
 "tail_drop_rem": [(IDX, "                    for (; k < u_bcnt; ++k) lp.insert(u_batch[k], u_d32[k]);\n                    n_sq4u += (uint64_t)u_bcnt;",
                         "                    (void)k;\n                    n_sq4u += (uint64_t)u_bcnt;")],
 # flush inserts only 24 of 32
 "flush_drop_q": [(IDX, "                    lp.insert8(u_batch + 24, u_d32 + 24);\n                    n_sq4u += 32;", "                    n_sq4u += 32;")],
 # scalar fallback: even/odd halves swapped
 "scalar_swap": [(K, "            S += c0 * (c0 - (int)qperm[2 * o + i]) + c1 * (c1 - (int)qperm[2 * o + w + i]);",
                     "            S += c0 * (c0 - (int)qperm[2 * o + w + i]) + c1 * (c1 - (int)qperm[2 * o + i]);")],
 # scalar fallback: tail chunk handled with the 32-byte layout
 "scalar_w32": [(K, "        const int w = (stride - o >= 32) ? 32 : 16;\n        for (int i = 0; i < w; ++i) {\n            const int c0",
                    "        const int w = (stride - o >= 32) ? 32 : 32;\n        for (int i = 0; i < w && o + i < stride; ++i) {\n            const int c0")],
 # query rounding truncates instead of round-half-up
 "prep_trunc": [(K, "        float v = std::floor((q_rot[j] - lo[j]) * k + 0.5f);", "        float v = std::floor((q_rot[j] - lo[j]) * k);")],
 # encode without clamp (nibble overflow on out-of-box values)
 "enc_noclamp": [(K, "        float c = std::floor((x[j] - cb.lo[j]) * inv + 0.5f);\n        c = std::min(15.f, std::max(0.f, c));",
                     "        float c = std::floor((x[j] - cb.lo[j]) * inv + 0.5f);\n        c = std::max(0.f, c);")],
 # buildSQ4U trains on a tiny sample (64 rows) instead of <=100k
 "build_sample64": [(IDX, "    const size_t nsamp = std::min<size_t>(live.size(), 100000);", "    const size_t nsamp = std::min<size_t>(live.size(), 64);")],
 # sq4u_active without the hnsw_seed requirement
 "no_seed_req": [(IDX, "const bool sq4u_active = params.sq4u && hnsw_seed_active && hasSQ4U() &&", "const bool sq4u_active = params.sq4u && hasSQ4U() && hasSQ4() &&")],
 # query buffer too short (natural-order copy written past the end)
 "qbuf_short": [(IDX, "        ctx.q_sq4u.resize((size_t)2 * sq4u_stride_ + (size_t)D);", "        ctx.q_sq4u.resize((size_t)2 * sq4u_stride_);")],
 # buildMultiTier: sq4u invalidation only clears the flag (records/codebook kept)
 "bmt_flagonly": [(IDX, "    clearSQ4U();   // sq4u codebook/codes were derived", "    has_sq4u_ = false;   // sq4u codebook/codes were derived")],
 # sq4u-path: descent result distance replaced by exact... (pool seed distance from SQ4 for the seed only)
 "seed_insert_sq4": [(IDX, "            mark_visited(r.id);\n            lp.insert(r.id, r.dist);\n        }\n        goto seeds_done;",
                           "            mark_visited(r.id);\n            lp.insert(r.id, sq4u_active ? sq4_dist1(r.id) : r.dist);\n        }\n        goto seeds_done;")],
 # insert encodes with step*2 (wrong codebook for new rows)
 "insert_step2": [(IDX, "        sq4u::Codebook cb; cb.step = sq4u_step_; cb.lo = sq4u_lo_;\n        sq4u::encode(xrot.data()",
                        "        sq4u::Codebook cb; cb.step = 2.f * sq4u_step_; cb.lo = sq4u_lo_;\n        sq4u::encode(xrot.data()")],
}
for f, a, b in M[name]:
    p = root / f; s = p.read_text()
    c = s.count(a)
    if c != 1: print(f"MUTATION {name}: pattern count {c} in {f}", file=sys.stderr); sys.exit(2)
    p.write_text(s.replace(a, b))
print(f"applied {name}")
