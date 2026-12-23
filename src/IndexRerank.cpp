#include "IndexSearchInternal.hpp"

namespace ArcFlare {

void ArcFlareIndex::rerankRawExactPool(const float* q_ptr, int Draw, int k_out,
                                       std::vector<std::pair<float, uint32_t>>& results, const uint8_t* q_u8,
                                       bool q_u8_ok, int32_t q_u8_nsq, int32_t q_u8_sum128, int u8_dpad_eff,
                                       std::vector<SearchResult>& final_results, bool pre_sorted) const {
    const size_t raw_n = rawNodeCount();
    const bool has_tomb = graph_->hasTombstones();
    const int nr = static_cast<int>(results.size());
    final_results.reserve(static_cast<size_t>(nr));

    const int Draw_rr = (!q_u8_ok && !raw_flat_.empty() && (is_angular_ || is_inner_product_))
                            ? trim_trailing_zeros_dim(q_ptr, Draw)
                            : Draw;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const bool q_all_le127 = false;
#else
    const bool q_all_le127 = q_u8_ok ? u8_all_le127(q_u8, u8_dpad_eff) : false;
#endif

    auto eval_raw_1x = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (q_u8_ok) {
            const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
            return (u8_dpad_eff >= 256)
                       ? l2_sq_u8_s8<true>(q_u8, q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], u8_dpad_eff)
                       : l2_sq_u8_s8<false>(q_u8, q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], u8_dpad_eff);
        }
        if (raw_flat_.empty() && has_raw_u8_) return evalRawS8Float(id, q_ptr);
        const uint16_t* vp = raw_flat_.data() + static_cast<size_t>(id) * Draw;
        return eval_fp16_metric(q_ptr, vp, Draw_rr, is_angular_, is_inner_product_);
    };
    auto eval_raw_4x = [&](const uint32_t ids[4], float out[4]) __attribute__((always_inline)) {
        if (q_u8_ok) {
            const int32_t nsq4[4] = {raw_u8_nsq_[ids[0]], raw_u8_nsq_[ids[1]], raw_u8_nsq_[ids[2]],
                                     raw_u8_nsq_[ids[3]]};
            const int8_t* p0 = raw_s8_.data() + static_cast<size_t>(ids[0]) * raw_u8_dpad_;
            const int8_t* p1 = raw_s8_.data() + static_cast<size_t>(ids[1]) * raw_u8_dpad_;
            const int8_t* p2 = raw_s8_.data() + static_cast<size_t>(ids[2]) * raw_u8_dpad_;
            const int8_t* p3 = raw_s8_.data() + static_cast<size_t>(ids[3]) * raw_u8_dpad_;
            if (u8_dpad_eff >= 256)
                l2_sq_u8_s8_4x<true>(q_u8, q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, u8_dpad_eff, out, true,
                                     q_all_le127);
            else
                l2_sq_u8_s8_4x<false>(q_u8, q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, u8_dpad_eff, out, true,
                                      q_all_le127);
            return;
        }
        if (raw_flat_.empty() && has_raw_u8_) {
            for (int b = 0; b < 4; ++b) out[b] = evalRawS8Float(ids[b], q_ptr);
            return;
        }
        const uint16_t* v0 = raw_flat_.data() + static_cast<size_t>(ids[0]) * Draw;
        const uint16_t* v1 = raw_flat_.data() + static_cast<size_t>(ids[1]) * Draw;
        const uint16_t* v2 = raw_flat_.data() + static_cast<size_t>(ids[2]) * Draw;
        const uint16_t* v3 = raw_flat_.data() + static_cast<size_t>(ids[3]) * Draw;
        eval_fp16_metric_4x(q_ptr, v0, v1, v2, v3, Draw_rr, is_angular_, is_inner_product_, out);
    };
    auto eval_raw_8x = [&](const uint32_t ids[8], float out[8]) __attribute__((always_inline)) {
        if (q_u8_ok) {
            const int8_t* ptrs[8] = {raw_s8_.data() + static_cast<size_t>(ids[0]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[1]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[2]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[3]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[4]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[5]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[6]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[7]) * raw_u8_dpad_};
            const int32_t nsq8[8] = {raw_u8_nsq_[ids[0]], raw_u8_nsq_[ids[1]], raw_u8_nsq_[ids[2]],
                                     raw_u8_nsq_[ids[3]], raw_u8_nsq_[ids[4]], raw_u8_nsq_[ids[5]],
                                     raw_u8_nsq_[ids[6]], raw_u8_nsq_[ids[7]]};
            if (u8_dpad_eff >= 256)
                l2_sq_u8_s8_8x<true>(q_u8, q_u8_nsq, q_u8_sum128, ptrs, nsq8, u8_dpad_eff, out, true, q_all_le127);
            else
                l2_sq_u8_s8_8x<false>(q_u8, q_u8_nsq, q_u8_sum128, ptrs, nsq8, u8_dpad_eff, out, true, q_all_le127);
            return;
        }
        if (raw_flat_.empty() && has_raw_u8_) {
            for (int b = 0; b < 8; ++b) out[b] = evalRawS8Float(ids[b], q_ptr);
            return;
        }
        const uint16_t* v0 = raw_flat_.data() + static_cast<size_t>(ids[0]) * Draw;
        const uint16_t* v1 = raw_flat_.data() + static_cast<size_t>(ids[1]) * Draw;
        const uint16_t* v2 = raw_flat_.data() + static_cast<size_t>(ids[2]) * Draw;
        const uint16_t* v3 = raw_flat_.data() + static_cast<size_t>(ids[3]) * Draw;
        const uint16_t* v4 = raw_flat_.data() + static_cast<size_t>(ids[4]) * Draw;
        const uint16_t* v5 = raw_flat_.data() + static_cast<size_t>(ids[5]) * Draw;
        const uint16_t* v6 = raw_flat_.data() + static_cast<size_t>(ids[6]) * Draw;
        const uint16_t* v7 = raw_flat_.data() + static_cast<size_t>(ids[7]) * Draw;
        eval_fp16_metric_8x(q_ptr, v0, v1, v2, v3, v4, v5, v6, v7, Draw_rr, is_angular_, is_inner_product_, out);
    };

    const bool use_fp16_ee =
        !q_u8_ok && !raw_flat_.empty() && !is_inner_product_ && Draw >= 512 && nr > k_out && k_out > 0 && k_out <= 32;

    if (use_fp16_ee) {
        if (!pre_sorted) {
            std::nth_element(results.begin(), results.begin() + k_out, results.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        float top_d[32];
        uint32_t top_id[32];
        int top_n = 0;
        int max_idx = 0;
        float tau = std::numeric_limits<float>::max();
        auto update_topk = [&](uint32_t id, float d) __attribute__((always_inline)) {
            if (top_n < k_out) {
                for (int t = 0; t < top_n; ++t) {
                    if (top_id[t] == id) return;
                }
                top_id[top_n] = id;
                top_d[top_n] = d;
                ++top_n;
                if (top_n == k_out) {
                    int mi = 0;
                    float mx = top_d[0];
                    for (int t = 1; t < k_out; ++t) {
                        if (top_d[t] > mx) {
                            mx = top_d[t];
                            mi = t;
                        }
                    }
                    max_idx = mi;
                    tau = mx;
                }
            } else if (d < tau) {
                for (int t = 0; t < k_out; ++t) {
                    if (top_id[t] == id) return;
                }
                top_id[max_idx] = id;
                top_d[max_idx] = d;
                int mi = 0;
                float mx = top_d[0];
                for (int t = 1; t < k_out; ++t) {
                    if (top_d[t] > mx) {
                        mx = top_d[t];
                        mi = t;
                    }
                }
                max_idx = mi;
                tau = mx;
            }
        };
        auto pf_full_k = [&](uint32_t pid) __attribute__((always_inline)) {
            if (static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat_.data() + static_cast<size_t>(pid) * Draw);
                const int ncl =
                    std::min(16, static_cast<int>((((uintptr_t)p & 63) + static_cast<size_t>(Draw) * 2 + 63) / 64));
                for (int cl = 0; cl < ncl; ++cl) af_pf_l1(p + 64 * cl);
            }
        };
        for (int i = 0; i < k_out; ++i) pf_full_k(static_cast<uint32_t>(results[i].second));
        int ri = 0;
        while (ri < nr && (ri < k_out || top_n < k_out)) {
            if (ri + 8 <= nr && (ri + 8 <= k_out || top_n + 8 <= k_out)) {
                bool valid[8];
                uint32_t ids_b[8];
                for (int b = 0; b < 8; ++b) {
                    const uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
                    valid[b] = (static_cast<size_t>(id_b) < raw_n) && (!has_tomb || !graph_->isTombstone(id_b));
                    ids_b[b] = id_b;
                }
                if (valid[0] && valid[1] && valid[2] && valid[3] && valid[4] && valid[5] && valid[6] && valid[7]) {
                    float batch_out[8];
                    eval_raw_8x(ids_b, batch_out);
                    for (int b = 0; b < 8; ++b) {
                        final_results.push_back({ids_b[b], batch_out[b], results[ri + b].first});
                        update_topk(ids_b[b], batch_out[b]);
                    }
                    ri += 8;
                    continue;
                }
            }
            const auto& [approx_d, id] = results[ri];
            if (static_cast<size_t>(id) < raw_n && (!has_tomb || !graph_->isTombstone(id))) {
                const float d_ex = eval_raw_1x(id);
                final_results.push_back({id, d_ex, approx_d});
                update_topk(id, d_ex);
            }
            ++ri;
        }
        if (top_n == k_out) {
            const int pf_cls = std::min(8, (Draw * 2 + 63) / 64);
            auto pf_fp16_pre = [&](uint32_t pid) __attribute__((always_inline)) {
                if (static_cast<size_t>(pid) < raw_n) {
                    const uint8_t* p =
                        reinterpret_cast<const uint8_t*>(raw_flat_.data() + static_cast<size_t>(pid) * Draw);
                    for (int cl = 0; cl < pf_cls; ++cl) af_pf_l1(p + 64 * cl);
                }
            };
            for (int pf = 0; pf < 6 && ri + pf < nr; ++pf) pf_fp16_pre(static_cast<uint32_t>(results[ri + pf].second));
            for (; ri < nr; ++ri) {
                if (ri + 6 < nr) pf_fp16_pre(static_cast<uint32_t>(results[ri + 6].second));
                const uint32_t id = static_cast<uint32_t>(results[ri].second);
                if (static_cast<size_t>(id) >= raw_n) continue;
                if (has_tomb && graph_->isTombstone(id)) continue;
                const uint16_t* vp = raw_flat_.data() + static_cast<size_t>(id) * Draw;
                const float ee_thr = is_angular_ ? (tau + 0.008f) : tau;
                const float d_ee = l2_sq_f32_fp16_early_exit(q_ptr, vp, Draw, ee_thr);
                if (d_ee < std::numeric_limits<float>::max()) {
                    const float d_ex = is_angular_ ? eval_raw_1x(id) : d_ee;
                    final_results.push_back({id, d_ex, results[ri].first});
                    update_topk(id, d_ex);
                }
            }
            return;
        }
    }

    constexpr int RERANK_PF = 8;
    const size_t rr_bytes = q_u8_ok ? static_cast<size_t>(u8_dpad_eff) : static_cast<size_t>(Draw_rr) * 2;
    auto pf_raw_rr = [&](uint32_t pid) __attribute__((always_inline)) {
        if (q_u8_ok || (raw_flat_.empty() && has_raw_u8_)) {
            if (static_cast<size_t>(pid) < raw_n) {
                af_pf_l1(&raw_u8_nsq_[pid]);
                const uint8_t* p =
                    reinterpret_cast<const uint8_t*>(raw_s8_.data() + static_cast<size_t>(pid) * raw_u8_dpad_);
                const int ncl = std::min(8, static_cast<int>((rr_bytes + 63) / 64));
                for (int cl = 0; cl < ncl; ++cl) af_pf_l1(p + 64 * cl);
            }
            return;
        }
        if (static_cast<size_t>(pid) < raw_n) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat_.data() + static_cast<size_t>(pid) * Draw);
            const int ncl = std::min(8, static_cast<int>((((uintptr_t)p & 63) + rr_bytes + 63) / 64));
            for (int cl = 0; cl < ncl; ++cl) af_pf_l1(p + 64 * cl);
        }
    };
    for (int pf = 0; pf < std::min(nr, 8 + RERANK_PF); ++pf) pf_raw_rr(static_cast<uint32_t>(results[pf].second));
    int ri = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (q_u8_ok) {
        for (; ri + 16 <= nr; ri += 16) {
            for (int pf = 0; pf < 16; ++pf) {
                const int pi = ri + 8 + RERANK_PF + pf;
                if (pi < nr) pf_raw_rr(static_cast<uint32_t>(results[pi].second));
            }
            bool all_ok = true;
            uint32_t ids_b[16];
            for (int b = 0; b < 16; ++b) {
                const uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
                ids_b[b] = id_b;
                if (static_cast<size_t>(id_b) >= raw_n || (has_tomb && graph_->isTombstone(id_b))) all_ok = false;
            }
            if (all_ok) {
                const int8_t* ptrs[16];
                int32_t nsq16[16];
                for (int b = 0; b < 16; ++b) {
                    ptrs[b] = raw_s8_.data() + static_cast<size_t>(ids_b[b]) * raw_u8_dpad_;
                    nsq16[b] = raw_u8_nsq_[ids_b[b]];
                }
                alignas(64) float batch_out[16];
                if (u8_dpad_eff >= 256)
                    l2_sq_u8_s8_16x<true>(q_u8, q_u8_nsq, q_u8_sum128, ptrs, nsq16, u8_dpad_eff, batch_out, true,
                                          q_all_le127);
                else
                    l2_sq_u8_s8_16x<false>(q_u8, q_u8_nsq, q_u8_sum128, ptrs, nsq16, u8_dpad_eff, batch_out, true,
                                           q_all_le127);
                for (int b = 0; b < 16; ++b) final_results.push_back({ids_b[b], batch_out[b], results[ri + b].first});
            } else {
                for (int b = 0; b < 16; ++b) {
                    const uint32_t id_b = ids_b[b];
                    if (static_cast<size_t>(id_b) >= raw_n || (has_tomb && graph_->isTombstone(id_b))) continue;
                    final_results.push_back({id_b, eval_raw_1x(id_b), results[ri + b].first});
                }
            }
        }
    }
#endif
    for (; ri + 8 <= nr; ri += 8) {
        for (int pf = 0; pf < 8; ++pf) {
            const int pi = ri + 8 + RERANK_PF + pf;
            if (pi < nr) pf_raw_rr(static_cast<uint32_t>(results[pi].second));
        }
        bool valid[8];
        uint32_t ids_b[8];
        for (int b = 0; b < 8; ++b) {
            const uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
            valid[b] = (static_cast<size_t>(id_b) < raw_n) && (!has_tomb || !graph_->isTombstone(id_b));
            ids_b[b] = id_b;
        }
        if (valid[0] && valid[1] && valid[2] && valid[3] && valid[4] && valid[5] && valid[6] && valid[7]) {
            float batch_out[8];
            eval_raw_8x(ids_b, batch_out);
            for (int b = 0; b < 8; ++b) final_results.push_back({ids_b[b], batch_out[b], results[ri + b].first});
        } else {
            for (int b = 0; b < 8; ++b) {
                if (!valid[b]) continue;
                final_results.push_back({ids_b[b], eval_raw_1x(ids_b[b]), results[ri + b].first});
            }
        }
    }
    for (; ri + 4 <= nr; ri += 4) {
        for (int pf = 0; pf < 4; ++pf) {
            const int pi = ri + 4 + pf + RERANK_PF;
            if (pi < nr) pf_raw_rr(static_cast<uint32_t>(results[pi].second));
        }
        bool valid[4];
        uint32_t ids_b[4];
        for (int b = 0; b < 4; ++b) {
            const uint32_t id_b = static_cast<uint32_t>(results[ri + b].second);
            valid[b] = (static_cast<size_t>(id_b) < raw_n) && (!has_tomb || !graph_->isTombstone(id_b));
            ids_b[b] = id_b;
        }
        if (valid[0] && valid[1] && valid[2] && valid[3]) {
            float batch_out[4];
            eval_raw_4x(ids_b, batch_out);
            for (int b = 0; b < 4; ++b) final_results.push_back({ids_b[b], batch_out[b], results[ri + b].first});
        } else {
            for (int b = 0; b < 4; ++b) {
                if (!valid[b]) continue;
                final_results.push_back({ids_b[b], eval_raw_1x(ids_b[b]), results[ri + b].first});
            }
        }
    }
    for (; ri < nr; ++ri) {
        const auto& [approx_d, id] = results[ri];
        if (static_cast<size_t>(id) >= raw_n) continue;
        if (has_tomb && graph_->isTombstone(id)) continue;
        final_results.push_back({id, eval_raw_1x(id), approx_d});
    }
}

} // namespace ArcFlare
