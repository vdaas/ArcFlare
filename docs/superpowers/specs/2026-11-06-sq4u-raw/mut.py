import sys, pathlib
# usage: mut.py <srcroot> <mutation-name> ; applies one mutation in place (exactly-once replacement)
root = pathlib.Path(sys.argv[1]); name = sys.argv[2]
IDX = "src/Index.cpp"; HDR = "include/arcflare/Index.hpp"; K = "include/arcflare/Sq4u.hpp"
M = {
 "lock_pre": [(IDX, "    std::shared_lock<std::shared_mutex> lock(graph_->mutex());\n    const size_t N = graph_->size();\n\n    // sq4u_active is read",
                    "    const bool sq4u_pre_ = hasSQ4U();\n    std::shared_lock<std::shared_mutex> lock(graph_->mutex());\n    const size_t N = graph_->size();\n\n    // sq4u_active is read"),
              (IDX, "params.sq4u && hnsw_seed_active && hasSQ4U() &&", "params.sq4u && hnsw_seed_active && sq4u_pre_ &&")],
 "beam_off": [(IDX, "            if (sq4u_active) {\n                SoAGraph::NeighborView u_csr", "            if (false && sq4u_active) {\n                SoAGraph::NeighborView u_csr")],
 "fp_const": [(IDX, "    run(sq8_codes_.data(), sq8_codes_.size());\n    run(sq8_max_.data(), sq8_max_.size() * sizeof(float));\n    return h;", "    (void)run; return 0;")],
 "fp_sizes": [(IDX, "    run(sq8_codes_.data(), sq8_codes_.size());\n    run(sq8_max_.data(), sq8_max_.size() * sizeof(float));\n    return h;", "    (void)run; return h;")],
 "fp_nomax": [(IDX, "    run(sq8_max_.data(), sq8_max_.size() * sizeof(float));\n    return h;", "    return h;")],
 "fp_nocodes": [(IDX, "    run(sq8_codes_.data(), sq8_codes_.size());\n    run(sq8_max_.data()", "    run(sq8_max_.data()")],
 "no_delete": [(IDX, "    if (!hasSQ4U()) {\n        std::error_code ec;", "    if (!hasSQ4U()) { return;\n        std::error_code ec;")],
 "load_nofp": [(IDX, "else if (fp != sq8Fingerprint()) bad(", "else if (false && fp != sq8Fingerprint()) bad(")],
 "bmt_noclear": [(IDX, "    clearSQ4U();   // sq4u codebook/codes were derived", "    // clearSQ4U();   // sq4u codebook/codes were derived")],
 "reg_drop": [(IDX, "    X(has_sq4u_ && sq4u_stride_ > 0, sq4u_rec_,         (size_t)sq4u_stride_,  \"sq4u_rec_\")           \\\n", "")],
 "ins_noenc": [(IDX, "        sq4u::encode(xrot.data(), cb, sq4u_rec_.data() + idx * (size_t)sq4u_stride_, sq4u_stride_);\n    }", "        (void)cb;\n    }")],
 "desc_sq4": [(IDX, "        if (sq4u_active) r = hnsw_upper_.descend([&](uint32_t id) { return sq4uDist1(id, ctx.q_sq4u.data(), q_sq4u_qq2); }, alive);", "        if (sq4u_active) r = hnsw_upper_.descend([&](uint32_t id) { return sq4_dist1(id); }, alive);")],
 "kern_swap": [(K, "        const __m256i qe = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o));\n        const __m256i qo = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 32));",
                   "        const __m256i qo = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o));\n        const __m256i qe = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 32));")],
 "kern_tail_swap": [(K, "        const __m128i qe = _mm_loadu_si128((const __m128i*)(qperm + 2 * o));\n        const __m128i qo = _mm_loadu_si128((const __m128i*)(qperm + 2 * o + 16));",
                        "        const __m128i qo = _mm_loadu_si128((const __m128i*)(qperm + 2 * o));\n        const __m128i qe = _mm_loadu_si128((const __m128i*)(qperm + 2 * o + 16));")],
 "clamp127": [(K, "        v = std::min(112.f, std::max(-112.f, v));", "        v = std::min(127.f, std::max(-127.f, v));")],
 "no_param": [(IDX, "const bool sq4u_active = params.sq4u && hnsw_seed_active", "const bool sq4u_active = hnsw_seed_active")],
 "no_finger_excl": [(IDX, "hasSQ4U() &&\n                             params.finger_gate_factor < 0.f && params.beam_rpq_filter_k == 0;", "hasSQ4U() &&\n                             params.beam_rpq_filter_k == 0;")],
 "no_rpq_excl": [(IDX, "params.finger_gate_factor < 0.f && params.beam_rpq_filter_k == 0;\n    if (params.sq4u && !sq4u_active)", "params.finger_gate_factor < 0.f;\n    if (params.sq4u && !sq4u_active)")],
 "beam_notomb": [(IDX, "                    uint32_t u = u_ids[ni];\n                    if (u >= N) [[unlikely]] continue;\n                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]] continue;",
                       "                    uint32_t u = u_ids[ni];\n                    if (u >= N) [[unlikely]] continue;")],
 "save_hdr_n": [(IDX, "        const uint64_t n = (uint64_t)sq4u_rec_.size() / (uint64_t)sq4u_stride_;", "        const uint64_t n = (uint64_t)graph_->size();")],
 "build_untrained_lo": [(K, "    for (int j = 0; j < d; ++j) cb.lo[j] = (float)(mean[j] - 7.5 * (double)best_s);", "    for (int j = 0; j < d; ++j) cb.lo[j] = (float)(mean[j] - 7.0 * (double)best_s);")],
 "dist_noqq2": [(K, "    return (h * h) * (float)(qq2 + 4 * S);", "    return (h * h) * (float)(4 * S);")],
 "fp_cached": [(HDR, "    float                sq4u_step_ = 0.f;\n", "    float                sq4u_step_ = 0.f;\n    uint64_t             sq4u_fp_ = 0;\n"),
                (IDX, "    has_sq4u_ = true;\n    fprintf(stderr, \"[buildSQ4U]", "    has_sq4u_ = true; sq4u_fp_ = sq8Fingerprint();\n    fprintf(stderr, \"[buildSQ4U]"),
                (IDX, "sq4u_stride_ = (int)st; has_sq4u_ = true; }", "sq4u_stride_ = (int)st; has_sq4u_ = true; sq4u_fp_ = fp; }"),
                (IDX, "        const uint64_t fp = sq8Fingerprint();\n        const uint64_t n = (uint64_t)sq4u_rec_.size()", "        const uint64_t fp = sq4u_fp_;\n        const uint64_t n = (uint64_t)sq4u_rec_.size()")],
}
for f, a, b in M[name]:
    p = root / f; s = p.read_text()
    c = s.count(a)
    if c != 1: print(f"MUTATION {name}: pattern count {c} in {f}", file=sys.stderr); sys.exit(2)
    p.write_text(s.replace(a, b))
print(f"applied {name}")
