#pragma once
// cmd/sub_unified.hpp — Unified ArcFlare::Index CLI commands:
//   create, query, attr, verify, export, rebalance
#include "cli_args.hpp"
#include "cli_common.hpp"
#include "vector_io.hpp"
#include "arcflare/ArcFlare.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cli_unified {

inline std::vector<uint8_t> pack_binary_rows(const FloatMatrix& mat, int dim_bits) {
    const int row_bytes = dim_bits / 8;
    std::vector<uint8_t> out(static_cast<size_t>(mat.n_rows) * static_cast<size_t>(row_bytes), 0);
    for (int i = 0; i < mat.n_rows; ++i) {
        const float* r = mat.row(i);
        uint8_t* dst = out.data() + static_cast<size_t>(i) * static_cast<size_t>(row_bytes);
        if (mat.n_cols == dim_bits) {
            for (int b = 0; b < dim_bits; ++b) {
                if (!std::isfinite(r[b])) {
                    throw std::invalid_argument("non-finite value in hamming input");
                }
                if (r[b] > 0.0f) dst[b >> 3] |= static_cast<uint8_t>(1u << (b & 7));
            }
        } else if (mat.n_cols == row_bytes) {
            for (int j = 0; j < row_bytes; ++j) {
                if (!std::isfinite(r[j])) {
                    throw std::invalid_argument("non-finite byte value in hamming input");
                }
                float v = r[j];
                if (v < 0.0f) v = 0.0f;
                if (v > 255.0f) v = 255.0f;
                dst[j] = static_cast<uint8_t>(v);
            }
        } else {
            throw std::invalid_argument("hamming input width must equal dim_bits or dim_bits/8");
        }
    }
    return out;
}

inline void print_results_formatted(const std::string& fmt, const std::vector<ArcFlare::SearchResult>& results,
                                    double elapsed_us) {
    if (fmt == "json") {
        printf("{\"elapsed_us\":%.2f,\"count\":%zu,\"results\":[", elapsed_us, results.size());
        for (size_t i = 0; i < results.size(); ++i) {
            if (i > 0) printf(",");
            printf("{\"id\":%u,\"distance\":%.6f}", results[i].id, results[i].distance);
        }
        printf("]}\n");
    } else if (fmt == "csv") {
        for (const auto& r : results) printf("%u,%.6f\n", r.id, r.distance);
    } else {
        printf("%-10s %14s\n", "ID", "DISTANCE");
        printf("---------- --------------\n");
        for (const auto& r : results) printf("%-10u %14.6f\n", r.id, r.distance);
        cli_log("[Query] %zu hit(s) in %.1fus\n", results.size(), elapsed_us);
    }
}

inline void apply_row_attrs(ArcFlare::Index& idx, uint32_t id,
                            const std::vector<std::pair<std::string, CliAttrValue>>& attrs) {
    for (const auto& [k, v] : attrs) {
        if (std::holds_alternative<int64_t>(v.val))
            idx.setAttrInt(id, k, std::get<int64_t>(v.val));
        else if (std::holds_alternative<double>(v.val))
            idx.setAttrDouble(id, k, std::get<double>(v.val));
        else
            idx.setAttrString(id, k, std::get<std::string>(v.val));
    }
}

} // namespace cli_unified

inline int run_create(int argc, char** argv) {
    auto pa = parse_cli_args(
        argc, argv,
        {"input", "i", "input-format", "metric", "m", "efc", "quant", "reorder", "threads", "dataset", "dim"});
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> --input <file|-> [options]\n"
                "  One-step Unified ArcFlare index creation (supports .fvecs, .bvecs, .csv, .tsv, .jsonl, stdin '-'"
#ifdef ARCFLARE_HAS_HDF5
                ", .h5/.hdf5"
#endif
                ").\n\n"
                "Options:\n"
                "  -i, --input <path|->    Vector file or '-' for stdin (JSONL 'attrs' are stored automatically)\n"
                "  --metric=<m>            l2 | cosine | ip | hamming (default: l2)\n"
                "  --m=<N>                 HNSW degree M (default: 24)\n"
                "  --efc=<N>               HNSW ef_construction (default: 200)\n"
                "  --quant=<q>             auto | sq4u | perdim-sq8 | fp16 | rabitq-fs (default: auto)\n"
                "  --reorder=<r>           auto | gorder | bfs | none (default: auto)\n"
                "  --threads=<N>           Build threads (default: 0 = auto)\n"
                "  --dataset=<name>        HDF5 dataset name (default: train)\n"
                "  --input-format=<fmt>    Input format override: auto | fvecs | bvecs | csv | tsv | jsonl | ndjson | "
                "hdf5\n"
                "  --dim=<N>               Dimension in bits for hamming when rows are packed bytes\n"
                "  --json                  Emit structured JSON summary\n"
                "  -q, --quiet             Suppress progress logs on stderr\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    std::string input = pa.get_opt("input");
    if (input.empty()) input = pa.get_opt("i");
    if (input.empty() && pa.pos.size() >= 2) input = pa.pos[1];
    if (input.empty()) {
        fprintf(stderr, "[Error] missing --input <file|->\n");
        return 1;
    }

    try {
        const std::string metric_s = pa.get_opt("metric", "l2");
        const ArcFlare::Metric metric = parse_unified_metric(metric_s);
        const int m = parse_int_arg(pa.get_opt("m", "24"), "m");
        const int efc = parse_int_arg(pa.get_opt("efc", "200"), "efc");
        const ArcFlare::Quantization quant = parse_unified_quant(pa.get_opt("quant", "auto"));
        const ArcFlare::ReorderMode reorder = parse_unified_reorder(pa.get_opt("reorder", "auto"));
        const int n_threads = parse_int_arg(pa.get_opt("threads", "0"), "threads");
        const std::string dataset = pa.get_opt("dataset", "train");
        const std::string in_fmt = pa.get_opt("input-format", "auto");

        const double t0 = now_sec();
        cli_log("[Load] reading %s...\n", input.c_str());
        FloatMatrix mat = load_vectors(input, in_fmt, dataset);
        if (mat.n_rows <= 0 || mat.n_cols <= 0) throw std::invalid_argument("input dataset is empty");

        ArcFlare::Config cfg;
        cfg.metric = metric;
        cfg.m = m;
        cfg.ef_construction = efc;
        cfg.quantization = quant;
        cfg.advanced.reorder_mode = reorder;
        cfg.advanced.reorder = (reorder != ArcFlare::ReorderMode::None);
        cfg.advanced.n_threads = n_threads;

        if (metric == ArcFlare::Metric::Hamming) {
            cfg.dimension = pa.has_opt("dim") ? parse_int_arg(pa.get_opt("dim"), "dim") : mat.n_cols;
            if (cfg.dimension <= 0 || cfg.dimension % 8 != 0) {
                throw std::invalid_argument("hamming dimension (bits) must be a positive multiple of 8");
            }
            const auto packed = cli_unified::pack_binary_rows(mat, cfg.dimension);
            ArcFlare::Index idx(cfg);
            idx.buildBinary(packed.data(), static_cast<size_t>(mat.n_rows));
            for (size_t i = 0; i < mat.attrs.size(); ++i) {
                if (!mat.attrs[i].empty()) cli_unified::apply_row_attrs(idx, static_cast<uint32_t>(i), mat.attrs[i]);
            }
            ensure_dir(idx_dir);
            idx.save(idx_dir);
            const double dt = now_sec() - t0;
            if (pa.json) {
                printf("{\"ok\":true,\"path\":\"%s\",\"size\":%zu,\"dimension\":%d,\"metric\":\"%s\","
                       "\"quantization\":\"%s\",\"elapsed_sec\":%.4f}\n",
                       json_escape(idx_dir).c_str(), idx.size(), idx.dimension(), metric_name_unified(idx.metric()),
                       quant_name_unified(idx.resolvedQuantization()), dt);
            } else {
                cli_log("[OK] created %s  N=%zu  D=%d  metric=%s  (%.2fs)\n", idx_dir.c_str(), idx.size(),
                        idx.dimension(), metric_name_unified(idx.metric()), dt);
            }
            return 0;
        }

        cfg.dimension = mat.n_cols;
        ArcFlare::Index idx(cfg);
        idx.build(mat.data.data(), static_cast<size_t>(mat.n_rows));
        for (size_t i = 0; i < mat.attrs.size(); ++i) {
            if (!mat.attrs[i].empty()) cli_unified::apply_row_attrs(idx, static_cast<uint32_t>(i), mat.attrs[i]);
        }
        ensure_dir(idx_dir);
        idx.save(idx_dir);
        const double dt = now_sec() - t0;
        if (pa.json) {
            printf("{\"ok\":true,\"path\":\"%s\",\"size\":%zu,\"dimension\":%d,\"metric\":\"%s\","
                   "\"quantization\":\"%s\",\"elapsed_sec\":%.4f}\n",
                   json_escape(idx_dir).c_str(), idx.size(), idx.dimension(), metric_name_unified(idx.metric()),
                   quant_name_unified(idx.resolvedQuantization()), dt);
        } else {
            cli_log("[OK] created %s  N=%zu  D=%d  metric=%s  quant=%s  (%.2fs)\n", idx_dir.c_str(), idx.size(),
                    idx.dimension(), metric_name_unified(idx.metric()), quant_name_unified(idx.resolvedQuantization()),
                    dt);
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] create: %s\n", e.what());
        return 1;
    }
}

inline int run_query(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"vec", "input", "i", "row", "k", "ef", "filter", "threads", "dataset"});
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> (--vec <v,...> | --input <file|-> [--row=0]) [options]\n"
                "  Query a Unified or legacy ArcFlare index with optional boolean filter expressions.\n\n"
                "Options:\n"
                "  --vec <v1,v2,...>       Inline query vector (comma-separated or JSON array)\n"
                "  --input <path|->        Query file (.fvecs/.bvecs/.csv/.jsonl/.h5) or stdin '-'\n"
                "  --row=<N>               Row index to query from --input (default: 0)\n"
                "  -k, --k=<N>             Number of neighbors (default: 10)\n"
                "  --ef=<N>                Search beam width (default: 64)\n"
                "  --filter \"<expr>\"       Filter expression (e.g. \"cat == 'news' AND score >= 50\")\n"
                "  --format=<fmt>          table | csv | json (default: table; --json sets json)\n"
                "  --dataset=<name>        HDF5 dataset name (default: test)\n"
                "  -q, --quiet             Suppress progress logs on stderr\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    try {
        const int k = parse_int_arg(pa.get_opt("k", "10"), "k");
        const int ef = parse_int_arg(pa.get_opt("ef", "64"), "ef");
        const int row = parse_int_arg(pa.get_opt("row", "0"), "row");
        const int n_threads = parse_int_arg(pa.get_opt("threads", "0"), "threads");
        const std::string filter_expr = pa.get_opt("filter");
        const std::string out_fmt = pa.effective_format("table");
        if (out_fmt != "table" && out_fmt != "csv" && out_fmt != "json") {
            throw std::invalid_argument("unsupported format '" + out_fmt + "' (expected table|csv|json)");
        }
        if (k <= 0) throw std::invalid_argument("k must be > 0");

        std::vector<float> qvec;
        const std::string input_path = pa.has_opt("input") ? pa.get_opt("input") : pa.get_opt("i");
        if (pa.has_opt("vec")) {
            qvec = parse_inline_vector(pa.get_opt("vec"));
        } else if (!input_path.empty()) {
            FloatMatrix mat = load_vectors(input_path, "auto", pa.get_opt("dataset", "test"));
            if (row < 0 || row >= mat.n_rows) throw std::out_of_range("row out of range");
            qvec.assign(mat.row(row), mat.row(row) + mat.n_cols);
        } else {
            throw std::invalid_argument("provide either --vec <v,...> or --input <file|->");
        }

        if (is_unified_index_dir(idx_dir)) {
            ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
            ArcFlare::SearchConfig sc;
            sc.k = k;
            sc.ef = ef;
            sc.n_threads = n_threads;
            const double t0 = now_us();
            std::vector<ArcFlare::SearchResult> results;
            if (idx.metric() == ArcFlare::Metric::Hamming) {
                FloatMatrix qm;
                qm.data = qvec;
                qm.n_rows = 1;
                qm.n_cols = static_cast<int>(qvec.size());
                const auto packed = cli_unified::pack_binary_rows(qm, idx.dimension());
                if (!filter_expr.empty()) {
                    results = idx.searchBinary(packed.data(), parse_filter_expr(filter_expr), sc);
                } else {
                    results = idx.searchBinary(packed.data(), sc);
                }
            } else {
                if (static_cast<int>(qvec.size()) != idx.dimension()) {
                    throw std::invalid_argument("query dimension " + std::to_string(qvec.size()) +
                                                " != index dimension " + std::to_string(idx.dimension()));
                }
                if (!filter_expr.empty()) {
                    results = idx.search(qvec.data(), parse_filter_expr(filter_expr), sc);
                } else {
                    results = idx.search(qvec.data(), sc);
                }
            }
            cli_unified::print_results_formatted(out_fmt, results, now_us() - t0);
            return 0;
        }

        if (!is_legacy_index_dir(idx_dir)) throw std::runtime_error("no ArcFlare index found in " + idx_dir);
        if (!filter_expr.empty()) {
            throw std::invalid_argument("--filter requires a Unified index created via 'arcflare create'");
        }
        auto idx = load_index(idx_dir);
        if (static_cast<int>(qvec.size()) != idx.dim()) {
            throw std::invalid_argument("query dimension " + std::to_string(qvec.size()) + " != index dimension " +
                                        std::to_string(idx.dim()));
        }
        ArcFlare::SearchParameters sp;
        sp.k = k;
        sp.ef = ef;
        ArcFlare::SearchContext ctx;
        const double t0 = now_us();
        auto results = idx.search(qvec, sp, ctx);
        cli_unified::print_results_formatted(out_fmt, results, now_us() - t0);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] query: %s\n", e.what());
        return 1;
    }
}

inline int run_attr(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"type"});
    if (pa.help || pa.pos.size() < 3) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage:\n"
                "  %s <idx_dir> set <id> <field> <value> [--type=auto|int|float|str]\n"
                "  %s <idx_dir> remove <id>\n"
                "  Manage metadata attributes on a Unified ArcFlare index.\n",
                argv[0], argv[0]);
        return pa.help ? 0 : 1;
    }
    const std::string idx_dir = pa.pos[0];
    const std::string action = pa.pos[1];
    try {
        if (!is_unified_index_dir(idx_dir)) {
            throw std::runtime_error("attr requires a Unified index at " + idx_dir);
        }
        ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
        const uint32_t id = parse_u32_arg(pa.pos[2], "id");
        if (action == "remove") {
            idx.removeAttributes(id);
            idx.save(idx_dir);
            if (pa.json)
                printf("{\"ok\":true,\"action\":\"remove\",\"id\":%u}\n", id);
            else
                cli_log("[OK] removed attrs for id=%u\n", id);
            return 0;
        }
        if (action == "set") {
            if (pa.pos.size() < 5) throw std::invalid_argument("set requires <id> <field> <value>");
            const std::string& field = pa.pos[3];
            const std::string& raw = pa.pos[4];
            const std::string ty = pa.get_opt("type", "auto");
            if (ty == "str") {
                idx.setAttrString(id, field, raw);
            } else if (ty == "int") {
                size_t used = 0;
                int64_t iv = std::stoll(raw, &used);
                if (used != raw.size()) throw std::invalid_argument("invalid int value: " + raw);
                idx.setAttrInt(id, field, iv);
            } else if (ty == "float") {
                char* end = nullptr;
                double dv = std::strtod(raw.c_str(), &end);
                if (end != raw.c_str() + raw.size() || !std::isfinite(dv)) {
                    throw std::invalid_argument("invalid float value: " + raw);
                }
                idx.setAttrDouble(id, field, dv);
            } else if (ty == "auto") {
                // Auto-detect int -> float -> str.
                bool done = false;
                try {
                    size_t used = 0;
                    int64_t iv = std::stoll(raw, &used);
                    if (used == raw.size()) {
                        idx.setAttrInt(id, field, iv);
                        done = true;
                    }
                } catch (...) {
                }
                if (!done) {
                    char* end = nullptr;
                    double dv = std::strtod(raw.c_str(), &end);
                    if (!raw.empty() && end == raw.c_str() + raw.size() && std::isfinite(dv)) {
                        idx.setAttrDouble(id, field, dv);
                    } else {
                        idx.setAttrString(id, field, raw);
                    }
                }
            } else {
                throw std::invalid_argument("unknown attribute type '" + ty + "' (expected auto|int|float|str)");
            }
            idx.save(idx_dir);
            if (pa.json) {
                printf("{\"ok\":true,\"action\":\"set\",\"id\":%u,\"field\":\"%s\"}\n", id, json_escape(field).c_str());
            } else {
                cli_log("[OK] set %s on id=%u\n", field.c_str(), id);
            }
            return 0;
        }
        throw std::invalid_argument("unknown attr action '" + action + "' (expected set|remove)");
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] attr: %s\n", e.what());
        return 1;
    }
}

inline int run_verify(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> [--json] [-q]\n"
                "  Verifies on-disk checksums and loads a Unified or legacy ArcFlare index.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }
    const std::string idx_dir = pa.pos[0];
    std::string norm_dir = idx_dir;
    while (norm_dir.size() > 1 && norm_dir.back() == '/') norm_dir.pop_back();
    namespace fs = std::filesystem;
    try {
        std::error_code dir_ec;
        const auto dir_st = fs::symlink_status(norm_dir, dir_ec);
        if (dir_ec || !fs::exists(dir_st)) throw std::runtime_error("directory not found: " + idx_dir);
        if (fs::is_symlink(dir_st)) throw std::runtime_error("index path must not be a symlink: " + idx_dir);
        if (!fs::is_directory(dir_st)) throw std::runtime_error("index path is not a directory: " + idx_dir);
        size_t file_count = 0;
        uint64_t total_bytes = 0;
        for (const auto& entry : fs::directory_iterator(idx_dir)) {
            std::error_code ec;
            if (entry.is_symlink(ec) || ec) {
                throw std::runtime_error("symlink or unreadable entry in index directory: " + entry.path().string());
            }
            if (entry.is_regular_file(ec) && !ec) {
                const auto fsz = entry.file_size(ec);
                if (ec) throw std::runtime_error("cannot stat file in index directory: " + entry.path().string());
                ++file_count;
                total_bytes += fsz;
            }
        }
        if (is_unified_index_dir(idx_dir)) {
            ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
            if (pa.json) {
                printf("{\"ok\":true,\"format\":\"unified\",\"path\":\"%s\",\"size\":%zu,\"dimension\":%d,"
                       "\"metric\":\"%s\",\"quantization\":\"%s\",\"files\":%zu,\"bytes\":%llu}\n",
                       json_escape(idx_dir).c_str(), idx.size(), idx.dimension(), metric_name_unified(idx.metric()),
                       quant_name_unified(idx.resolvedQuantization()), file_count,
                       static_cast<unsigned long long>(total_bytes));
            } else {
                printf("[OK] unified index verified  N=%zu  D=%d  metric=%s  quant=%s  files=%zu  bytes=%llu\n",
                       idx.size(), idx.dimension(), metric_name_unified(idx.metric()),
                       quant_name_unified(idx.resolvedQuantization()), file_count,
                       static_cast<unsigned long long>(total_bytes));
            }
            return 0;
        }
        if (is_legacy_index_dir(idx_dir)) {
            auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
            bool mt_ok = false;
            try {
                idx.loadMultiTier(idx_dir);
                mt_ok = true;
            } catch (...) {
            }
            const char* ms = idx.isInnerProduct() ? "inner_product" : (idx.isAngular() ? "angular" : "l2");
            if (pa.json) {
                printf("{\"ok\":true,\"format\":\"legacy\",\"path\":\"%s\",\"size\":%zu,\"dimension\":%d,"
                       "\"metric\":\"%s\",\"multi_tier\":%s,\"files\":%zu,\"bytes\":%llu}\n",
                       json_escape(idx_dir).c_str(), idx.size(), idx.dim(), ms, mt_ok ? "true" : "false", file_count,
                       static_cast<unsigned long long>(total_bytes));
            } else {
                printf("[OK] legacy index verified  N=%zu  D=%d  metric=%s  multi_tier=%s  files=%zu  bytes=%llu\n",
                       idx.size(), idx.dim(), ms, mt_ok ? "yes" : "no", file_count,
                       static_cast<unsigned long long>(total_bytes));
            }
            return 0;
        }
        throw std::runtime_error("no ArcFlare index files found in " + idx_dir);
    } catch (const std::exception& e) {
        if (pa.json)
            printf("{\"ok\":false,\"path\":\"%s\",\"error\":\"%s\"}\n", json_escape(idx_dir).c_str(),
                   json_escape(e.what()).c_str());
        else
            fprintf(stderr, "[FAIL] verify: %s\n", e.what());
        return 1;
    }
}

inline int run_export(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"output", "o"});
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> [--output <file|->] [--format=csv|jsonl|fvecs]\n"
                "  Exports live stored vectors from a legacy or Unified ArcFlare index.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }
    const std::string idx_dir = pa.pos[0];
    const std::string out_path = pa.has_opt("output") ? pa.get_opt("output") : pa.get_opt("o", "-");
    const std::string fmt = pa.effective_format("csv");
    try {
        if (fmt != "csv" && fmt != "jsonl" && fmt != "ndjson" && fmt != "fvecs") {
            throw std::invalid_argument("unsupported export format '" + fmt + "' (expected csv|jsonl|fvecs)");
        }
        std::vector<float> flat_f32;
        std::vector<uint32_t> export_ids;
        bool has_export_ids = false;
        int n_rows = 0;
        int dim = 0;

        if (is_unified_index_dir(idx_dir)) {
            ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
            if (idx.metric() == ArcFlare::Metric::Hamming) {
                throw std::runtime_error("export currently supports dense float indexes only");
            }
            const auto* dense = idx.rawDense();
            if (!dense || !dense->rawFlat()) throw std::runtime_error("unified index has no stored raw vectors");
            dim = idx.dimension();
            const int internal_dim = dense->dim();
            const float scale = (idx.metric() == ArcFlare::Metric::InnerProduct) ? idx.ipMaxNorm() : 1.0f;
            const auto& id2ext = dense->idToExternal();
            const uint16_t* raw = dense->rawFlat();
            std::vector<std::pair<uint32_t, size_t>> ordered;
            ordered.reserve(dense->nodeCount());
            for (size_t i = 0; i < dense->nodeCount(); ++i) {
                if (!dense->isNodeAlive(static_cast<uint32_t>(i))) continue;
                const uint32_t ext_id = (i < id2ext.size()) ? id2ext[i] : static_cast<uint32_t>(i);
                ordered.emplace_back(ext_id, i);
            }
            std::sort(ordered.begin(), ordered.end());
            export_ids.reserve(ordered.size());
            flat_f32.reserve(ordered.size() * static_cast<size_t>(dim));
            for (const auto& [ext_id, slot] : ordered) {
                const uint16_t* row = raw + slot * static_cast<size_t>(internal_dim);
                for (int j = 0; j < dim; ++j) flat_f32.push_back(ArcFlare::fp16_to_float(row[j]) * scale);
                export_ids.push_back(ext_id);
                ++n_rows;
            }
            has_export_ids = true;
        } else if (is_legacy_index_dir(idx_dir)) {
            auto idx = load_index(idx_dir);
            dim = idx.dim();
            const uint16_t* raw = idx.rawFlat();
            if (!raw) throw std::runtime_error("legacy index has no stored raw vectors");
            for (size_t i = 0; i < idx.nodeCount(); ++i) {
                if (!idx.isNodeAlive(static_cast<uint32_t>(i))) continue;
                const uint16_t* row = raw + i * static_cast<size_t>(dim);
                for (int j = 0; j < dim; ++j) flat_f32.push_back(ArcFlare::fp16_to_float(row[j]));
                ++n_rows;
            }
        } else {
            throw std::runtime_error("no ArcFlare index found in " + idx_dir);
        }

        const std::vector<uint32_t>* ids_ptr = has_export_ids ? &export_ids : nullptr;
        if (out_path == "-") {
            write_vectors(std::cout, fmt, flat_f32.data(), n_rows, dim, ids_ptr);
            std::cout.flush();
            if (!std::cout) throw std::runtime_error("failed to write exported vectors to stdout");
        } else {
            std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("cannot open output file: " + out_path);
            write_vectors(ofs, fmt, flat_f32.data(), n_rows, dim, ids_ptr);
            ofs.flush();
            if (!ofs) throw std::runtime_error("failed to write exported vectors to " + out_path);
        }
        cli_log("[OK] exported %d vector(s) (dim=%d, format=%s)\n", n_rows, dim, fmt.c_str());
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] export: %s\n", e.what());
        return 1;
    }
}

inline int run_rebalance(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"m", "efc"});
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> [--m=0] [--efc=0] [--json]\n"
                "  Rebuilds the HNSW graph and re-calibrates quantization over all live vectors in a Unified index.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }
    const std::string idx_dir = pa.pos[0];
    try {
        if (!is_unified_index_dir(idx_dir))
            throw std::runtime_error("rebalance requires a Unified index at " + idx_dir);
        const size_t new_m = static_cast<size_t>(std::max(0, parse_int_arg(pa.get_opt("m", "0"), "m")));
        const size_t new_efc = static_cast<size_t>(std::max(0, parse_int_arg(pa.get_opt("efc", "0"), "efc")));
        const double t0 = now_sec();
        ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
        idx.rebalance(new_m, new_efc);
        idx.save(idx_dir);
        const double dt = now_sec() - t0;
        if (pa.json) {
            printf("{\"ok\":true,\"path\":\"%s\",\"size\":%zu,\"elapsed_sec\":%.4f}\n", json_escape(idx_dir).c_str(),
                   idx.size(), dt);
        } else {
            cli_log("[OK] rebalanced %s  N=%zu  (%.2fs)\n", idx_dir.c_str(), idx.size(), dt);
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] rebalance: %s\n", e.what());
        return 1;
    }
}
