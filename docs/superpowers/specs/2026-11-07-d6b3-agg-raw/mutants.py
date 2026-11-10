#!/usr/bin/env python3
"""Fixed mutant set for d6b3_agg (written BEFORE the first mutant run). Usage: mutants.py <src-root> <Mname>
Each mutant is ONE exactly-once text replacement. M-perf is functionally equivalent (measurement-only)."""
import sys
IDX = "src/Index.cpp"
G = "const bool d6b3_agg_active = params.d6b3_agg && sq4u_active && params.term_eps_fp16 < 0.0f && !raw_flat_.empty();"   # final-tree guard text (see spec: amended after run 1)
NTH = "std::nth_element(results.begin(), results.begin() + refine_n, results.end());"
PUSH8 = "final_results.push_back({results[ri + b].second, batch_out[b], results[ri + b].first});"
K8 = ("float batch_out[8];\n                    l2_sq_f32_fp16_8x(q_ptr, vecs[0], vecs[1], vecs[2], vecs[3], vecs[4], vecs[5], vecs[6], vecs[7], Draw, batch_out);")
M = {
 "M1":  (IDX, "&& !use_rpq_beam && !raw_flat_.empty() && !d6b3_agg_active;", "&& !use_rpq_beam && !raw_flat_.empty();"),                     # implicit stays on
 "M2":  (IDX, G, "const bool d6b3_agg_active = params.d6b3_agg && params.term_eps_fp16 < 0.0f && !raw_flat_.empty();"),                                                 # sq4u_active ignored
 "M2b": (IDX, G, "const bool d6b3_agg_active = params.d6b3_agg && sq4u_active && !raw_flat_.empty();"),                                                                 # term_eps_fp16 ignored
 "M3":  (IDX, "std::max<size_t>(static_cast<size_t>(rerank_n_env), static_cast<size_t>(k_out)) : results.size();", "static_cast<size_t>(rerank_n_env) : results.size();"),  # no clamp to k
 "M4":  (IDX, NTH, "if (d6b3_agg_active) std::nth_element(results.begin(), results.begin() + refine_n, results.end(), std::greater<>()); else " + NTH),  # keeps the WORST R
 "M5":  (IDX, PUSH8, "final_results.push_back({results[ri + b].second, results[ri + b].first, results[ri + b].first});"),                          # approx distance returned
 "M6":  (IDX, PUSH8, "final_results.push_back({results[ri + 7 - b].second, batch_out[b], results[ri + b].first});"),                              # id/lane mismatch
 "M7":  (IDX, "for (; ri < nr; ++ri) {   // scalar tail (< 8)", "for (; ri < 0; ++ri) {   // scalar tail (< 8)"),                                   # tail dropped
 "M8a": (IDX, "valid[b] = (static_cast<size_t>(id_b) * Draw + Draw <= raw_flat_.size()) && !graph_->isTombstone(id_b);\n                    vecs[b] = valid[b] ? raw_flat_.data() + static_cast<size_t>(id_b) * Draw : nullptr;\n                }\n                if (valid[0] && valid[1] && valid[2] && valid[3] && valid[4] && valid[5] && valid[6] && valid[7]) {\n                    float batch_out[8];\n                    l2_sq_f32_fp16_8x(q_ptr, vecs[0], vecs[1], vecs[2], vecs[3], vecs[4], vecs[5], vecs[6], vecs[7], Draw, batch_out);\n                    for (int b = 0; b < 8; ++b)\n                        final_results.push_back({results[ri + b].second, batch_out[b]",
         "valid[b] = (static_cast<size_t>(id_b) * Draw + Draw <= raw_flat_.size());\n                    vecs[b] = valid[b] ? raw_flat_.data() + static_cast<size_t>(id_b) * Draw : nullptr;\n                }\n                if (valid[0] && valid[1] && valid[2] && valid[3] && valid[4] && valid[5] && valid[6] && valid[7]) {\n                    float batch_out[8];\n                    l2_sq_f32_fp16_8x(q_ptr, vecs[0], vecs[1], vecs[2], vecs[3], vecs[4], vecs[5], vecs[6], vecs[7], Draw, batch_out);\n                    for (int b = 0; b < 8; ++b)\n                        final_results.push_back({results[ri + b].second, batch_out[b]"),   # tombstone check dropped (8-wide valid[])
 "M8b": (IDX, "                if (graph_->isTombstone(static_cast<uint32_t>(id))) continue;\n                final_results.push_back({id, l2_sq_f32_fp16(q_ptr, raw_flat_.data() + static_cast<size_t>(id) * Draw, Draw), approx_d});",
               "                final_results.push_back({id, l2_sq_f32_fp16(q_ptr, raw_flat_.data() + static_cast<size_t>(id) * Draw, Draw), approx_d});"),  # tombstone check dropped (scalar tail)
 "M9a": (IDX, "valid[b] = (static_cast<size_t>(id_b) * Draw + Draw <= raw_flat_.size()) && !graph_->isTombstone(id_b);\n                    vecs[b] = valid[b] ? raw_flat_.data() + static_cast<size_t>(id_b) * Draw : nullptr;\n                }\n                if (valid[0] && valid[1] && valid[2] && valid[3] && valid[4] && valid[5] && valid[6] && valid[7]) {\n                    float batch_out[8];\n                    l2_sq_f32_fp16_8x(q_ptr, vecs[0], vecs[1], vecs[2], vecs[3], vecs[4], vecs[5], vecs[6], vecs[7], Draw, batch_out);\n                    for (int b = 0; b < 8; ++b)\n                        final_results.push_back({results[ri + b].second, batch_out[b]",
         "valid[b] = !graph_->isTombstone(id_b);\n                    vecs[b] = valid[b] ? raw_flat_.data() + static_cast<size_t>(id_b) * Draw : nullptr;\n                }\n                if (valid[0] && valid[1] && valid[2] && valid[3] && valid[4] && valid[5] && valid[6] && valid[7]) {\n                    float batch_out[8];\n                    l2_sq_f32_fp16_8x(q_ptr, vecs[0], vecs[1], vecs[2], vecs[3], vecs[4], vecs[5], vecs[6], vecs[7], Draw, batch_out);\n                    for (int b = 0; b < 8; ++b)\n                        final_results.push_back({results[ri + b].second, batch_out[b]"),   # range check dropped (8-wide valid[])
 "M9b": (IDX, "                if (static_cast<size_t>(id) * Draw + Draw > raw_flat_.size()) continue;\n                if (graph_->isTombstone(static_cast<uint32_t>(id))) continue;\n                final_results.push_back({id, l2_sq_f32_fp16(q_ptr, raw_flat_.data()",
               "                if (graph_->isTombstone(static_cast<uint32_t>(id))) continue;\n                final_results.push_back({id, l2_sq_f32_fp16(q_ptr, raw_flat_.data()"),  # range check dropped (scalar tail)
 "M10": (IDX, "            int ri = 0;\n            for (; ri + 8 <= nr; ri += 8) {\n                if (pf_on)", "            int ri = pf_on ? 0 : 8;\n            for (; ri + 8 <= nr; ri += 8) {\n                if (pf_on)"),   # pf off skips the first block
 "M11": (IDX, "for (int cl = 0; cl < n_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);\n                ctx.d6b3_pf_lines += static_cast<uint64_t>(n_cl);", "for (int cl = 0; cl <= n_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);\n                ctx.d6b3_pf_lines += static_cast<uint64_t>(n_cl + 1);"),   # one line too many
 "M12": (IDX, K8, K8 + "\n                    l2_sq_f32_fp16_8x(q_ptr, vecs[0], vecs[1], vecs[2], vecs[3], vecs[4], vecs[5], vecs[6], vecs[7], Draw, batch_out);"),   # 8x called twice (count drift)
 "M13": (IDX, "for (int i = lp.cur_; i < lp.size_; ++i) {\n            if (!BeamPool::checked(lp.data_[i].id)) {", "for (int i = lp.cur_; i < lp.size_; ++i) {\n            if (true) {"),   # tail flush re-adds checked ids -> duplicates
 "M14": (IDX, "need_sq8_q && !implicit_active && !d6b3_agg_active && results.size()", "need_sq8_q && !implicit_active && results.size()"),   # C8 removed
 "M15": (IDX, G, "const bool d6b3_agg_active = (params.d6b3_agg || params.sq4u) && sq4u_active && params.term_eps_fp16 < 0.0f && !raw_flat_.empty();"),   # flag-off leak
 "M16": (IDX, "const int n_cl = (Draw * 2 + 63) / 64;", "const int n_cl = (d_eff_ * 2 + 63) / 64;"),   # n_cl from the wrong dimension (D=128 hides it)
 "M17": (IDX, "} else if (d6b3_agg_active) {", "} else if (d6b3_agg_active && !(params.fp16_early_exit_factor >= 0.0f)) {"),   # feef falls into the old early-exit rerank
 "M18": (IDX, G, "const bool d6b3_agg_active = params.d6b3_agg && sq4u_active && params.term_eps_fp16 < 0.0f;"),   # fp16-store guard dropped (added after run 1)
 "M-perf": (IDX, "const uint32_t nxt = static_cast<uint32_t>(results[pi].second);\n                if (static_cast<size_t>(nxt) * Draw + Draw > raw_flat_.size()) return;\n                const char* p",
                 "const uint32_t nxt = static_cast<uint32_t>(results[pi > 0 ? pi - 1 : 0].second);\n                if (static_cast<size_t>(nxt) * Draw + Draw > raw_flat_.size()) return;\n                const char* p"),   # prefetch the WRONG id: result-neutral, detectable only by measurement
}
if __name__ == "__main__":
    root, name = sys.argv[1], sys.argv[2]
    f, old, new = M[name]
    p = f"{root}/{f}"; s = open(p).read()
    if s.count(old) != 1:
        print(f"APPLY_FAIL {name}: pattern count {s.count(old)}"); sys.exit(1)
    open(p, "w").write(s.replace(old, new)); print(f"applied {name}")
