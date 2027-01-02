#pragma once
// tools/vector_io.hpp — Zero-dependency vector I/O (.fvecs, .bvecs, .csv, .tsv, .jsonl, stdin, inline, optional HDF5)
// and recursive-descent Filter AST expression parser.
#include "arcflare/ArcFlare.hpp"
#include "arcflare/Filter.hpp"

#ifdef ARCFLARE_HAS_HDF5
#include "hdf5_io.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

struct CliAttrValue {
    std::variant<int64_t, double, std::string> val;
};

struct FloatMatrix {
    std::vector<float> data;
    int n_rows = 0;
    int n_cols = 0;
    // Optional per-row metadata extracted from JSONL {"vector": [...], "attrs": {...}}.
    std::vector<std::vector<std::pair<std::string, CliAttrValue>>> attrs;

    const float* row(int i) const { return data.data() + static_cast<size_t>(i) * static_cast<size_t>(n_cols); }
};

namespace cli_vec_detail {

inline std::string to_lower(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

inline std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline std::string detect_format(const std::string& path, const std::string& explicit_fmt) {
    if (!explicit_fmt.empty() && explicit_fmt != "auto") {
        const std::string fmt = to_lower(explicit_fmt);
        if (fmt == "h5") return "hdf5";
        return fmt;
    }
    if (path == "-") return "auto-stdin";
    const auto dot = path.rfind('.');
    if (dot == std::string::npos) return "csv";
    const std::string ext = to_lower(path.substr(dot + 1));
    if (ext == "h5" || ext == "hdf5") return "hdf5";
    if (ext == "fvecs") return "fvecs";
    if (ext == "bvecs") return "bvecs";
    if (ext == "jsonl" || ext == "ndjson") return "jsonl";
    if (ext == "tsv") return "tsv";
    return "csv";
}

inline bool parse_float_token(std::string_view tok, float& out) {
    tok = trim_sv(tok);
    if (tok.empty()) return false;
    std::string tmp(tok);
    char* end = nullptr;
    const float v = std::strtof(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline std::vector<float> parse_delimited_row(std::string_view line, bool& is_valid_numeric) {
    is_valid_numeric = true;
    std::vector<float> vals;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == ',' || line[i] == '\r')) ++i;
        if (i >= line.size()) break;
        const size_t start = i;
        while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != ',' && line[i] != '\r') ++i;
        float v = 0.0f;
        if (!parse_float_token(line.substr(start, i - start), v)) {
            is_valid_numeric = false;
            return {};
        }
        vals.push_back(v);
    }
    return vals;
}

inline FloatMatrix read_fvecs(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open fvecs file: " + path);
    FloatMatrix mat;
    int32_t dim = 0;
    while (ifs.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
        if (dim <= 0 || dim > (1 << 20)) throw std::runtime_error("fvecs: invalid dimension in " + path);
        if (mat.n_cols == 0)
            mat.n_cols = dim;
        else if (dim != mat.n_cols)
            throw std::runtime_error("fvecs: inconsistent vector dimension in " + path);
        const size_t off = mat.data.size();
        mat.data.resize(off + static_cast<size_t>(dim));
        if (!ifs.read(reinterpret_cast<char*>(mat.data.data() + off),
                      static_cast<std::streamsize>(dim) * static_cast<std::streamsize>(sizeof(float)))) {
            throw std::runtime_error("fvecs: truncated vector payload in " + path);
        }
        for (int32_t j = 0; j < dim; ++j) {
            if (!std::isfinite(mat.data[off + static_cast<size_t>(j)])) {
                throw std::runtime_error("fvecs: non-finite float value in " + path);
            }
        }
        ++mat.n_rows;
    }
    if (ifs.gcount() != 0) throw std::runtime_error("fvecs: truncated dimension header in " + path);
    return mat;
}

inline FloatMatrix read_bvecs(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open bvecs file: " + path);
    FloatMatrix mat;
    std::vector<uint8_t> row_u8;
    int32_t dim = 0;
    while (ifs.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
        if (dim <= 0 || dim > (1 << 20)) throw std::runtime_error("bvecs: invalid dimension in " + path);
        if (mat.n_cols == 0) {
            mat.n_cols = dim;
            row_u8.resize(static_cast<size_t>(dim));
        } else if (dim != mat.n_cols) {
            throw std::runtime_error("bvecs: inconsistent vector dimension in " + path);
        }
        if (!ifs.read(reinterpret_cast<char*>(row_u8.data()), static_cast<std::streamsize>(dim))) {
            throw std::runtime_error("bvecs: truncated vector payload in " + path);
        }
        const size_t off = mat.data.size();
        mat.data.resize(off + static_cast<size_t>(dim));
        for (int32_t j = 0; j < dim; ++j) mat.data[off + static_cast<size_t>(j)] = static_cast<float>(row_u8[j]);
        ++mat.n_rows;
    }
    if (ifs.gcount() != 0) throw std::runtime_error("bvecs: truncated dimension header in " + path);
    return mat;
}

inline FloatMatrix read_csv_stream(std::istream& is, const std::string& label) {
    FloatMatrix mat;
    std::string line;
    size_t lineno = 0;
    bool first_data = true;
    while (std::getline(is, line)) {
        ++lineno;
        const std::string_view t = trim_sv(line);
        if (t.empty() || t.front() == '#') continue;
        bool ok = false;
        auto vals = parse_delimited_row(t, ok);
        if (!ok) {
            if (first_data) {
                first_data = false;
                continue; // skip CSV header row
            }
            throw std::runtime_error(label + ":" + std::to_string(lineno) + ": invalid numeric value");
        }
        if (vals.empty()) continue;
        if (vals.size() > (1u << 20)) {
            throw std::runtime_error(label + ":" + std::to_string(lineno) + ": vector dimension exceeds limit");
        }
        first_data = false;
        if (mat.n_cols == 0)
            mat.n_cols = static_cast<int>(vals.size());
        else if (static_cast<int>(vals.size()) != mat.n_cols) {
            throw std::runtime_error(label + ":" + std::to_string(lineno) + ": expected " + std::to_string(mat.n_cols) +
                                     " columns, got " + std::to_string(vals.size()));
        }
        mat.data.insert(mat.data.end(), vals.begin(), vals.end());
        ++mat.n_rows;
    }
    return mat;
}

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view s) : s_(s) {}

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    char peek() {
        skip_ws();
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != c) {
            throw std::runtime_error(std::string("JSON: expected '") + c + "' at offset " + std::to_string(pos_));
        }
        ++pos_;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("JSON: unterminated escape");
                char e = s_[pos_++];
                switch (e) {
                case '"':
                    out.push_back('"');
                    break;
                case '\\':
                    out.push_back('\\');
                    break;
                case '/':
                    out.push_back('/');
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                default:
                    throw std::runtime_error("JSON: unsupported escape sequence");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }

    std::variant<int64_t, double> parse_number() {
        skip_ws();
        const size_t start = pos_;
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ == start) throw std::runtime_error("JSON: expected number at offset " + std::to_string(pos_));
        const std::string num(s_.substr(start, pos_ - start));
        if (!is_float) {
            try {
                size_t used = 0;
                int64_t iv = std::stoll(num, &used);
                if (used == num.size()) return iv;
            } catch (...) {
            }
        }
        char* end = nullptr;
        double dv = std::strtod(num.c_str(), &end);
        if (end != num.c_str() + num.size() || !std::isfinite(dv)) {
            throw std::runtime_error("JSON: invalid number '" + num + "'");
        }
        return dv;
    }

    std::vector<float> parse_float_array() {
        expect('[');
        std::vector<float> vals;
        if (peek() == ']') {
            ++pos_;
            return vals;
        }
        while (true) {
            auto n = parse_number();
            float f = std::holds_alternative<int64_t>(n) ? static_cast<float>(std::get<int64_t>(n))
                                                         : static_cast<float>(std::get<double>(n));
            if (!std::isfinite(f)) throw std::runtime_error("JSON: non-finite float in vector");
            vals.push_back(f);
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect(']');
            return vals;
        }
    }

    static constexpr int kMaxNestingDepth = 64;

    void skip_value(int depth = 0) {
        if (depth > kMaxNestingDepth) throw std::runtime_error("JSON: maximum nesting depth exceeded");
        const char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '[') {
            ++pos_;
            if (peek() == ']') {
                ++pos_;
                return;
            }
            while (true) {
                skip_value(depth + 1);
                if (peek() == ',') {
                    ++pos_;
                    continue;
                }
                expect(']');
                return;
            }
        } else if (c == '{') {
            ++pos_;
            if (peek() == '}') {
                ++pos_;
                return;
            }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value(depth + 1);
                if (peek() == ',') {
                    ++pos_;
                    continue;
                }
                expect('}');
                return;
            }
        } else if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
        } else if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
        } else if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
        } else {
            (void)parse_number();
        }
    }

    std::vector<std::pair<std::string, CliAttrValue>> parse_attrs_object() {
        expect('{');
        std::vector<std::pair<std::string, CliAttrValue>> attrs;
        if (peek() == '}') {
            ++pos_;
            return attrs;
        }
        while (true) {
            std::string key = parse_string();
            expect(':');
            const char vc = peek();
            if (vc == '"') {
                attrs.push_back({std::move(key), CliAttrValue{parse_string()}});
            } else if (vc == '-' || std::isdigit(static_cast<unsigned char>(vc))) {
                auto num = parse_number();
                if (std::holds_alternative<int64_t>(num)) {
                    attrs.push_back({std::move(key), CliAttrValue{std::get<int64_t>(num)}});
                } else {
                    attrs.push_back({std::move(key), CliAttrValue{std::get<double>(num)}});
                }
            } else {
                skip_value();
            }
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect('}');
            return attrs;
        }
    }

private:
    std::string_view s_;
    size_t pos_ = 0;
};

inline FloatMatrix read_jsonl_stream(std::istream& is, const std::string& label, const std::string& first_line = "",
                                     bool has_first = false) {
    FloatMatrix mat;
    std::string line;
    size_t lineno = 0;
    bool use_first = has_first;
    while (true) {
        if (use_first) {
            line = first_line;
            use_first = false;
        } else if (!std::getline(is, line)) {
            break;
        }
        ++lineno;
        const std::string_view t = trim_sv(line);
        if (t.empty()) continue;

        MiniJsonParser p(t);
        std::vector<float> vec;
        std::vector<std::pair<std::string, CliAttrValue>> row_attrs;
        const char ch = p.peek();
        if (ch == '[') {
            vec = p.parse_float_array();
        } else if (ch == '{') {
            p.expect('{');
            bool got_vec = false;
            if (p.peek() != '}') {
                while (true) {
                    const std::string key = p.parse_string();
                    p.expect(':');
                    if (key == "vector" || key == "vec" || key == "embedding") {
                        vec = p.parse_float_array();
                        got_vec = true;
                    } else if (key == "attrs" || key == "metadata") {
                        row_attrs = p.parse_attrs_object();
                    } else {
                        p.skip_value();
                    }
                    if (p.peek() == ',') {
                        p.expect(',');
                        continue;
                    }
                    break;
                }
            }
            p.expect('}');
            if (!got_vec) {
                throw std::runtime_error(label + ":" + std::to_string(lineno) +
                                         ": JSONL object missing 'vector' field");
            }
        } else {
            throw std::runtime_error(label + ":" + std::to_string(lineno) + ": expected '[' or '{' in JSONL");
        }

        if (p.peek() != '\0') {
            throw std::runtime_error(label + ":" + std::to_string(lineno) + ": trailing characters in JSONL record");
        }
        if (vec.empty()) {
            throw std::runtime_error(label + ":" + std::to_string(lineno) + ": empty vector");
        }
        if (vec.size() > (1u << 20)) {
            throw std::runtime_error(label + ":" + std::to_string(lineno) + ": vector dimension exceeds limit");
        }
        if (mat.n_cols == 0)
            mat.n_cols = static_cast<int>(vec.size());
        else if (static_cast<int>(vec.size()) != mat.n_cols) {
            throw std::runtime_error(label + ":" + std::to_string(lineno) + ": inconsistent vector dimension");
        }
        mat.data.insert(mat.data.end(), vec.begin(), vec.end());
        mat.attrs.push_back(std::move(row_attrs));
        ++mat.n_rows;
    }
    return mat;
}

} // namespace cli_vec_detail

inline std::vector<float> parse_inline_vector(std::string_view s) {
    s = cli_vec_detail::trim_sv(s);
    if (s.empty()) throw std::invalid_argument("empty vector");
    if (s.front() == '[') {
        cli_vec_detail::MiniJsonParser p(s);
        auto v = p.parse_float_array();
        if (p.peek() != '\0') throw std::invalid_argument("trailing characters in inline vector: " + std::string(s));
        if (v.empty()) throw std::invalid_argument("empty vector");
        return v;
    }
    bool ok = false;
    auto v = cli_vec_detail::parse_delimited_row(s, ok);
    if (!ok || v.empty()) throw std::invalid_argument("invalid inline vector: " + std::string(s));
    return v;
}

inline FloatMatrix load_vectors(const std::string& path, const std::string& format = "auto",
                                const std::string& dataset = "train") {
    const std::string fmt = cli_vec_detail::detect_format(path, format);
    if (fmt == "hdf5") {
#ifdef ARCFLARE_HAS_HDF5
        H5FloatDataset ds = h5_read_float(path, dataset);
        FloatMatrix mat;
        mat.data = std::move(ds.data);
        mat.n_rows = ds.n_rows;
        mat.n_cols = ds.n_cols;
        return mat;
#else
        (void)dataset;
        throw std::runtime_error(
            "HDF5 support is disabled in this arcflare CLI build; use .fvecs, .bvecs, .csv, or .jsonl");
#endif
    }
    if (fmt == "fvecs") return cli_vec_detail::read_fvecs(path);
    if (fmt == "bvecs") return cli_vec_detail::read_bvecs(path);
    if (fmt == "jsonl" || fmt == "ndjson") {
        if (path == "-") return cli_vec_detail::read_jsonl_stream(std::cin, "<stdin>");
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("cannot open jsonl file: " + path);
        return cli_vec_detail::read_jsonl_stream(ifs, path);
    }
    if (fmt == "auto-stdin") {
        std::string first;
        while (std::getline(std::cin, first)) {
            const auto t = cli_vec_detail::trim_sv(first);
            if (t.empty()) continue;
            if (t.front() == '{' || t.front() == '[') {
                return cli_vec_detail::read_jsonl_stream(std::cin, "<stdin>", first, true);
            }
            std::istringstream combined(first + "\n");
            FloatMatrix m1 = cli_vec_detail::read_csv_stream(combined, "<stdin>");
            FloatMatrix m2 = cli_vec_detail::read_csv_stream(std::cin, "<stdin>");
            if (m1.n_rows == 0) return m2;
            if (m2.n_rows == 0) return m1;
            if (m1.n_cols != m2.n_cols) throw std::runtime_error("<stdin>: inconsistent vector dimension");
            m1.data.insert(m1.data.end(), m2.data.begin(), m2.data.end());
            m1.n_rows += m2.n_rows;
            return m1;
        }
        return {};
    }
    if (fmt == "csv" || fmt == "tsv") {
        if (path == "-") return cli_vec_detail::read_csv_stream(std::cin, "<stdin>");
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("cannot open vector file: " + path);
        return cli_vec_detail::read_csv_stream(ifs, path);
    }
    throw std::invalid_argument("unsupported input format '" + fmt +
                                "' (expected auto|fvecs|bvecs|csv|tsv|jsonl|ndjson|hdf5)");
}

inline void write_vectors(std::ostream& os, const std::string& format, const float* data, int n_rows, int dim,
                          const std::vector<uint32_t>* ids = nullptr) {
    const std::string fmt = cli_vec_detail::to_lower(format);
    if (fmt == "fvecs") {
        const int32_t d = static_cast<int32_t>(dim);
        for (int i = 0; i < n_rows; ++i) {
            os.write(reinterpret_cast<const char*>(&d), sizeof(d));
            os.write(reinterpret_cast<const char*>(data + static_cast<size_t>(i) * static_cast<size_t>(dim)),
                     static_cast<std::streamsize>(dim) * static_cast<std::streamsize>(sizeof(float)));
        }
        return;
    }
    if (fmt == "jsonl" || fmt == "ndjson") {
        for (int i = 0; i < n_rows; ++i) {
            const uint32_t id = (ids && static_cast<size_t>(i) < ids->size()) ? (*ids)[static_cast<size_t>(i)]
                                                                              : static_cast<uint32_t>(i);
            os << "{\"id\":" << id << ",\"vector\":[";
            const float* row = data + static_cast<size_t>(i) * static_cast<size_t>(dim);
            for (int j = 0; j < dim; ++j) {
                if (j > 0) os << ',';
                os << row[j];
            }
            os << "]}\n";
        }
        return;
    }
    for (int i = 0; i < n_rows; ++i) {
        const float* row = data + static_cast<size_t>(i) * static_cast<size_t>(dim);
        for (int j = 0; j < dim; ++j) {
            if (j > 0) os << ',';
            os << row[j];
        }
        os << '\n';
    }
}

// ── Filter AST Expression Parser ─────────────────────────────────────────────
// Grammar:
//   expr     := or_expr EOF
//   or_expr  := and_expr ( ("OR" | "||") and_expr )*
//   and_expr := not_expr ( ("AND" | "&&") not_expr )*
//   not_expr := ("NOT" | "!") not_expr | primary
//   primary  := "(" or_expr ")" | comparison
//   comparison := IDENT ( "==" | "=" | "!=" | "<" | "<=" | ">" | ">=" ) value
//               | IDENT "BETWEEN" number "AND" number
//               | IDENT "IN" "(" value ("," value)* ")"
namespace cli_filter_detail {

struct Literal {
    enum Kind { Int, Double, Str } kind;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
};

class FilterExprParser {
public:
    explicit FilterExprParser(std::string_view expr) : s_(expr) {}

    ArcFlare::Filter parse() {
        ArcFlare::Filter f = parse_or();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::invalid_argument("filter: unexpected token at offset " + std::to_string(pos_) + ": '" +
                                        std::string(s_.substr(pos_)) + "'");
        }
        return f;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool match_kw(std::string_view kw) {
        skip_ws();
        if (pos_ + kw.size() > s_.size()) return false;
        for (size_t i = 0; i < kw.size(); ++i) {
            if (std::toupper(static_cast<unsigned char>(s_[pos_ + i])) !=
                std::toupper(static_cast<unsigned char>(kw[i]))) {
                return false;
            }
        }
        if (pos_ + kw.size() < s_.size()) {
            const char next = s_[pos_ + kw.size()];
            if (std::isalnum(static_cast<unsigned char>(next)) || next == '_') return false;
        }
        pos_ += kw.size();
        return true;
    }

    bool match_sym(std::string_view sym) {
        skip_ws();
        if (s_.substr(pos_, sym.size()) == sym) {
            pos_ += sym.size();
            return true;
        }
        return false;
    }

    std::string parse_ident() {
        skip_ws();
        const size_t start = pos_;
        while (pos_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '_' ||
                                    s_[pos_] == '.' || s_[pos_] == '-')) {
            ++pos_;
        }
        if (pos_ == start) {
            throw std::invalid_argument("filter: expected field name at offset " + std::to_string(pos_));
        }
        return std::string(s_.substr(start, pos_ - start));
    }

    Literal parse_literal() {
        skip_ws();
        if (pos_ >= s_.size()) throw std::invalid_argument("filter: expected value at end of expression");
        if (s_[pos_] == '"' || s_[pos_] == '\'') {
            const char q = s_[pos_++];
            std::string out;
            while (pos_ < s_.size()) {
                char c = s_[pos_++];
                if (c == q) return Literal{Literal::Str, 0, 0.0, std::move(out)};
                if (c == '\\' && pos_ < s_.size()) {
                    out.push_back(s_[pos_++]);
                } else {
                    out.push_back(c);
                }
            }
            throw std::invalid_argument("filter: unterminated string literal");
        }
        const size_t start = pos_;
        bool is_float = false;
        if (s_[pos_] == '-' || s_[pos_] == '+') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ == start) {
            throw std::invalid_argument("filter: expected literal at offset " + std::to_string(pos_));
        }
        const std::string tok(s_.substr(start, pos_ - start));
        if (!is_float) {
            try {
                size_t used = 0;
                int64_t iv = std::stoll(tok, &used);
                if (used == tok.size()) return Literal{Literal::Int, iv, static_cast<double>(iv), {}};
            } catch (...) {
            }
        }
        char* end = nullptr;
        double dv = std::strtod(tok.c_str(), &end);
        if (end != tok.c_str() + tok.size() || !std::isfinite(dv)) {
            throw std::invalid_argument("filter: invalid numeric literal '" + tok + "'");
        }
        return Literal{Literal::Double, 0, dv, {}};
    }

    static constexpr int kMaxNestingDepth = 64;

    ArcFlare::Filter parse_or(int depth = 0) {
        ArcFlare::Filter lhs = parse_and(depth);
        while (match_kw("OR") || match_sym("||")) {
            lhs = ArcFlare::Filter::or_(lhs, parse_and(depth));
        }
        return lhs;
    }

    ArcFlare::Filter parse_and(int depth = 0) {
        ArcFlare::Filter lhs = parse_not(depth);
        while (match_kw("AND") || match_sym("&&")) {
            lhs = ArcFlare::Filter::and_(lhs, parse_not(depth));
        }
        return lhs;
    }

    ArcFlare::Filter parse_not(int depth = 0) {
        if (depth > kMaxNestingDepth) throw std::invalid_argument("filter: maximum nesting depth exceeded");
        if (match_kw("NOT") || match_sym("!")) return ArcFlare::Filter::not_(parse_not(depth + 1));
        return parse_primary(depth);
    }

    ArcFlare::Filter parse_primary(int depth = 0) {
        if (depth > kMaxNestingDepth) throw std::invalid_argument("filter: maximum nesting depth exceeded");
        if (match_sym("(")) {
            ArcFlare::Filter inner = parse_or(depth + 1);
            if (!match_sym(")")) throw std::invalid_argument("filter: missing ')' at offset " + std::to_string(pos_));
            return inner;
        }
        const std::string field = parse_ident();
        if (match_kw("BETWEEN")) {
            const Literal lo = parse_literal();
            if (!match_kw("AND")) throw std::invalid_argument("filter: BETWEEN requires AND");
            const Literal hi = parse_literal();
            if (lo.kind == Literal::Str || hi.kind == Literal::Str) {
                throw std::invalid_argument("filter: BETWEEN requires numeric bounds");
            }
            if (lo.kind == Literal::Int && hi.kind == Literal::Int) {
                return ArcFlare::Filter::between(field, lo.i, hi.i);
            }
            const double dlo = (lo.kind == Literal::Int) ? static_cast<double>(lo.i) : lo.d;
            const double dhi = (hi.kind == Literal::Int) ? static_cast<double>(hi.i) : hi.d;
            return ArcFlare::Filter::between(field, dlo, dhi);
        }
        if (match_kw("IN")) {
            if (!match_sym("(")) throw std::invalid_argument("filter: IN requires '('");
            std::vector<Literal> vals;
            if (!match_sym(")")) {
                while (true) {
                    vals.push_back(parse_literal());
                    if (match_sym(",")) continue;
                    if (!match_sym(")")) throw std::invalid_argument("filter: IN missing ')'");
                    break;
                }
            }
            if (vals.empty()) return ArcFlare::Filter::in(field, std::vector<ArcFlare::FilterValue>{});
            if (vals[0].kind == Literal::Str) {
                std::vector<ArcFlare::FilterValue> sv;
                sv.reserve(vals.size());
                for (const auto& l : vals) {
                    if (l.kind != Literal::Str) throw std::invalid_argument("filter: mixed types in IN");
                    sv.emplace_back(l.s);
                }
                return ArcFlare::Filter::in(field, std::move(sv));
            }
            if (vals[0].kind == Literal::Int) {
                bool any_float = false;
                for (const auto& l : vals) {
                    if (l.kind == Literal::Str) throw std::invalid_argument("filter: mixed types in IN");
                    if (l.kind == Literal::Double) any_float = true;
                }
                if (!any_float) {
                    std::vector<ArcFlare::FilterValue> iv;
                    iv.reserve(vals.size());
                    for (const auto& l : vals) iv.emplace_back(l.i);
                    return ArcFlare::Filter::in(field, std::move(iv));
                }
            }
            std::vector<ArcFlare::FilterValue> dv;
            dv.reserve(vals.size());
            for (const auto& l : vals) {
                if (l.kind == Literal::Str) throw std::invalid_argument("filter: mixed types in IN");
                dv.emplace_back(l.kind == Literal::Int ? static_cast<double>(l.i) : l.d);
            }
            return ArcFlare::Filter::in(field, std::move(dv));
        }

        std::string op;
        if (match_sym("=="))
            op = "==";
        else if (match_sym("!="))
            op = "!=";
        else if (match_sym("<="))
            op = "<=";
        else if (match_sym(">="))
            op = ">=";
        else if (match_sym("<"))
            op = "<";
        else if (match_sym(">"))
            op = ">";
        else if (match_sym("="))
            op = "==";
        else
            throw std::invalid_argument("filter: expected operator at offset " + std::to_string(pos_));

        const Literal v = parse_literal();
        if (v.kind == Literal::Str) {
            if (op == "==") return ArcFlare::Filter::eq(field, v.s);
            if (op == "!=") return ArcFlare::Filter::ne(field, v.s);
            throw std::invalid_argument("filter: operator '" + op + "' unsupported for strings");
        }
        if (v.kind == Literal::Int) {
            if (op == "==") return ArcFlare::Filter::eq(field, v.i);
            if (op == "!=") return ArcFlare::Filter::ne(field, v.i);
            if (op == "<") return ArcFlare::Filter::lt(field, v.i);
            if (op == "<=") return ArcFlare::Filter::le(field, v.i);
            if (op == ">") return ArcFlare::Filter::gt(field, v.i);
            return ArcFlare::Filter::ge(field, v.i);
        }
        if (op == "==") return ArcFlare::Filter::eq(field, v.d);
        if (op == "!=") return ArcFlare::Filter::ne(field, v.d);
        if (op == "<") return ArcFlare::Filter::lt(field, v.d);
        if (op == "<=") return ArcFlare::Filter::le(field, v.d);
        if (op == ">") return ArcFlare::Filter::gt(field, v.d);
        return ArcFlare::Filter::ge(field, v.d);
    }

    std::string_view s_;
    size_t pos_ = 0;
};

} // namespace cli_filter_detail

inline ArcFlare::Filter parse_filter_expr(std::string_view expr) {
    cli_filter_detail::FilterExprParser p(expr);
    return p.parse();
}
