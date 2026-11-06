import sys, pathlib
# usage: mymut.py <srcroot> <mutation-name> ; reviewer's own mutants (exactly-once replacement)
root = pathlib.Path(sys.argv[1]); name = sys.argv[2]
IDX = "src/Index.cpp"; HDR = "include/arcflare/Index.hpp"; K = "include/arcflare/Sq4u.hpp"
M = {
 # fingerprint over the wrong bytes: only the first SQ8 row, no per-node max
 "fp_head": [(IDX, "    run(sq8_codes_.data(), sq8_codes_.size());\n    run(sq8_max_.data(), sq8_max_.size() * sizeof(float));\n    return h;",
                   "    run(sq8_codes_.data(), std::min<size_t>(64, sq8_codes_.size()));\n    return h;")],
 # fingerprint over sq8_norm_ instead of codes+max
 "fp_norm": [(IDX, "    run(sq8_codes_.data(), sq8_codes_.size());\n    run(sq8_max_.data(), sq8_max_.size() * sizeof(float));\n    return h;",
                   "    run(sq8_norm_.data(), sq8_norm_.size() * sizeof(float));\n    return h;")],
 # wrong record stride in buildSQ4U
 "stride_plus16": [(IDX, "    sq4u_stride_ = sq4u::stride_for(d);", "    sq4u_stride_ = sq4u::stride_for(d) + 16;")],
 # tail chunk skipped (off-by-one style)
 "tail_skip": [(K, "    if (o < stride) {   // 16-byte tail chunk", "    if (o + 16 < stride) {   // 16-byte tail chunk")],
 # second accumulator dropped
 "kern_acc1_drop": [(K, "    return hsum_i32(_mm256_add_epi32(acc0, acc1));", "    return hsum_i32(acc0);")],
 # training picks the WORST clip by MSE
 "train_worst": [(K, "        if (best < 0 || mse < best) { best = mse; best_s = s; }", "        if (best < 0 || mse > best) { best = mse; best_s = s; }")],
 # per-dim offset at the mean (box covers only the upper half)
 "train_lo_mean": [(K, "    for (int j = 0; j < d; ++j) cb.lo[j] = (float)(mean[j] - 7.5 * (double)best_s);", "    for (int j = 0; j < d; ++j) cb.lo[j] = (float)(mean[j]);")],
 # no per-dim offset at all (lo = 0)
 "train_lo_zero": [(K, "    for (int j = 0; j < d; ++j) cb.lo[j] = (float)(mean[j] - 7.5 * (double)best_s);", "    for (int j = 0; j < d; ++j) cb.lo[j] = 0.f * (float)mean[j];")],
 # step 4x too coarse
 "train_step_x4": [(K, "    cb.step = best_s;", "    cb.step = best_s * 4.f;")],
 # buildSQ4U without the graph unique lock
 "build_nolock": [(IDX, "    std::unique_lock<std::shared_mutex> lock(graph_->mutex());\n    const size_t N = graph_->size();\n    const int d = d_eff_;",
                        "    const size_t N = graph_->size();\n    const int d = d_eff_;")],
 # sidecar header: d_eff and stride written swapped
 "save_swap_de_st": [(IDX, "f.write(reinterpret_cast<const char*>(&de), 4);\n        f.write(reinterpret_cast<const char*>(&st), 4);",
                           "f.write(reinterpret_cast<const char*>(&st), 4);\n        f.write(reinterpret_cast<const char*>(&de), 4);")],
 # sidecar load: no stride check
 "load_nostride": [(IDX, "else if ((int)de != d_eff_ || (int)st != sq4u::stride_for(d_eff_)) bad(", "else if ((int)de != d_eff_) bad(")],
 # sidecar load: trailing bytes accepted
 "load_notrail": [(IDX, "                else if (f.peek() != std::ifstream::traits_type::eof()) bad(\"trailing bytes\");\n", "")],
 # descent fallback (all upper nodes tombstoned) keeps the SQ4 quantizer
 "desc_fallback_sq4": [(IDX, "                const float d = seed_d1(ep);", "                const float d = sq4_dist1(ep);"),
                       (IDX, "                if (alive(id)) { r.id = id; r.dist = seed_d1(id); }", "                if (alive(id)) { r.id = id; r.dist = sq4_dist1(id); }")],
 # pf2hop-equivalent prefetch removed from the sq4u block
 "pf2hop_off": [(IDX, "                if (pf2hop_active && lp.cur_ < lp.size_) {\n                    ++n_pf2hop;\n                    auto pf_records_u",
                      "                if (false && pf2hop_active && lp.cur_ < lp.size_) {\n                    ++n_pf2hop;\n                    auto pf_records_u")],
 # insert path does not grow the store
 "ins_nogrow": [(IDX, "        if (sq4u_rec_.size() < needed) sq4u_rec_.resize(needed, uint8_t(0));\n        sq4u::Codebook cb;",
                      "        (void)needed;\n        sq4u::Codebook cb;")],
 # sq4u_active without the store check
 "no_store_check": [(IDX, "params.sq4u && hnsw_seed_active && hasSQ4U() &&", "params.sq4u && hnsw_seed_active &&")],
 # FINGER exclusion boundary: finger_gate_factor == 0 (gate ON in the SQ4 path) wrongly treated as off
 "finger_le0": [(IDX, "params.finger_gate_factor < 0.f && params.beam_rpq_filter_k == 0;", "params.finger_gate_factor <= 0.f && params.beam_rpq_filter_k == 0;")],
 # stats side effect: the tombstone counter marks visited (changes traversal only when tombstones exist)
 "tomb_count_side": [(IDX, "                    if (has_tomb) for (int k = 0; k < n; ++k) n_sq4u_tomb += graph_->isTombstone(u_batch[k]) ? 1u : 0u;",
                           "                    for (int k = 0; k < n; ++k) n_sq4u_tomb += graph_->isTombstone(u_batch[k]) ? 1u : 0u;")],
 # beam block counts beam evals but uses SQ4 distance in flush (beam quantizer wrong)
 "beam_sq4dist": [(IDX, "                    sq4uDistN(u_batch, 32, uq, q_sq4u_qq2, u_d32);", "                    sq4Dist32x(u_batch, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, u_d32);")],
 # query uses the wrong dimension count (first half only)
 "q_halfdim": [(IDX, "        sq4u::prepare_query(ctx.q_rot.data(), D, sq4u_lo_.data()", "        sq4u::prepare_query(ctx.q_rot.data(), D / 2, sq4u_lo_.data()")],
 # buildMultiTier invalidation via flag only (records kept) -- equivalent? hasSQ4U false either way
 "insert_stale_lo": [(IDX, "        sq4u::Codebook cb; cb.step = sq4u_step_; cb.lo = sq4u_lo_;\n        sq4u::encode(xrot.data()",
                           "        sq4u::Codebook cb; cb.step = sq4u_step_; cb.lo.assign(sq4u_lo_.size(), 0.f);\n        sq4u::encode(xrot.data()")],
 # 32-batch flush returns garbage distances (0)
 "flush_garbage": [(IDX, "                    sq4uDistN(u_batch, 32, uq, q_sq4u_qq2, u_d32);", "                    std::fill(u_d32, u_d32 + 32, 0.f);")],
 # tail path ranks with SQ4 instead of sq4u
 "tail_sq4": [(IDX, "                    sq4uDistN(u_batch, u_bcnt, uq, q_sq4u_qq2, u_d32);", "                    for (int k2 = 0; k2 < u_bcnt; ++k2) u_d32[k2] = sq4_dist1(u_batch[k2]);")],
 # whole beam ranks with SQ4 (flush + tail)
 "beam_both_sq4": [(IDX, "                    sq4uDistN(u_batch, 32, uq, q_sq4u_qq2, u_d32);", "                    sq4Dist32x(u_batch, ctx.q_sq8.data(), q_max_sq8, q_nsq_sq8, q_sq8_sum, u_d32);"),
                   (IDX, "                    sq4uDistN(u_batch, u_bcnt, uq, q_sq4u_qq2, u_d32);", "                    for (int k2 = 0; k2 < u_bcnt; ++k2) u_d32[k2] = sq4_dist1(u_batch[k2]);")],
}
for f, a, b in M[name]:
    p = root / f; s = p.read_text()
    c = s.count(a)
    if c != 1: print(f"MUTATION {name}: pattern count {c} in {f}", file=sys.stderr); sys.exit(2)
    p.write_text(s.replace(a, b))
print(f"applied {name}")
