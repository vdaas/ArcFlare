#pragma once
// tools/cli_args.hpp — Zero-dependency CLI flag parser, JSON escaping, quiet logging, and typo hints.
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

inline bool& cli_quiet_flag() noexcept {
    static bool q = false;
    return q;
}

inline void cli_set_quiet(bool q) noexcept {
    cli_quiet_flag() = q;
}

inline bool cli_is_quiet() noexcept {
    return cli_quiet_flag();
}

inline void cli_log(const char* fmt, ...) {
    if (cli_quiet_flag()) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
}

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

struct ParsedArgs {
    std::vector<std::string> pos;
    std::unordered_map<std::string, std::string> opts;
    std::unordered_set<std::string> flags;

    bool help = false;
    bool version = false;
    bool quiet = false;
    bool json = false;
    std::string format;

    bool has_flag(const std::string& name) const { return flags.count(name) > 0; }
    bool has_opt(const std::string& name) const { return opts.count(name) > 0; }

    std::string get_opt(const std::string& name, const std::string& def = "") const {
        auto it = opts.find(name);
        return (it != opts.end()) ? it->second : def;
    }

    std::string effective_format(const std::string& def = "text") const {
        if (json) return "json";
        if (!format.empty()) return format;
        return def;
    }
};

// Parse argv[1..argc-1] preserving positional order.
// Supports:
//   -h / --help, -V / --version, -q / --quiet, --json
//   --format=<val> / --format <val>
//   --key=val (always treated as option)
//   --key val (when `key` is listed in value_opts)
//   -k <val> (alias for --k when "k" is in value_opts)
//   `--` terminates option parsing; `-` alone is kept as positional (stdin).
inline ParsedArgs parse_cli_args(int argc, char** argv, const std::vector<std::string>& value_opts = {},
                                 const std::vector<std::string>& bool_flags = {}) {
    ParsedArgs pa;
    std::unordered_set<std::string> vset(value_opts.begin(), value_opts.end());
    std::unordered_set<std::string> bset(bool_flags.begin(), bool_flags.end());
    vset.insert("format");

    bool after_dd = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        if (after_dd || a == "-" || a.empty() || a[0] != '-') {
            pa.pos.emplace_back(a);
            continue;
        }
        if (a == "--") {
            after_dd = true;
            continue;
        }
        if (a == "-h" || a == "--help") {
            pa.help = true;
            continue;
        }
        if (a == "-V" || a == "--version") {
            pa.version = true;
            continue;
        }
        if (a == "-q" || a == "--quiet") {
            pa.quiet = true;
            continue;
        }
        if (a == "--json") {
            pa.json = true;
            pa.format = "json";
            continue;
        }
        if (a == "-k" || a == "-i" || a == "-o") {
            const std::string key(a.substr(1));
            if (vset.count(key) > 0) {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for option -" + key);
                }
                pa.opts[key] = argv[++i];
                continue;
            }
        }
        if (a.size() > 2 && a[0] == '-' && a[1] == '-') {
            const std::string_view rest = a.substr(2);
            const size_t eq = rest.find('=');
            if (eq != std::string_view::npos) {
                const std::string key(rest.substr(0, eq));
                const std::string val(rest.substr(eq + 1));
                if (key == "format") {
                    pa.format = val;
                    if (val == "json") pa.json = true;
                } else {
                    pa.opts[key] = val;
                }
                continue;
            }
            const std::string key(rest);
            if (bset.count(key) > 0) {
                pa.flags.insert(key);
                continue;
            }
            if (vset.count(key) > 0) {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for option --" + key);
                }
                const std::string val(argv[++i]);
                if (key == "format") {
                    pa.format = val;
                    if (val == "json") pa.json = true;
                } else {
                    pa.opts[key] = val;
                }
                continue;
            }
        }
        pa.pos.emplace_back(a);
    }
    if (pa.quiet || pa.json) cli_set_quiet(true);
    return pa;
}

inline size_t levenshtein_distance(std::string_view a, std::string_view b) {
    const size_t m = a.size();
    const size_t n = b.size();
    std::vector<size_t> prev(n + 1), cur(n + 1);
    for (size_t j = 0; j <= n; ++j) prev[j] = j;
    for (size_t i = 1; i <= m; ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= n; ++j) {
            const size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        prev.swap(cur);
    }
    return prev[n];
}

inline std::string suggest_subcommand(std::string_view input, const std::vector<std::string>& commands) {
    std::string best;
    size_t best_d = 4; // suggest only when distance <= 3
    for (const auto& c : commands) {
        const size_t d = levenshtein_distance(input, c);
        if (d < best_d) {
            best_d = d;
            best = c;
        }
    }
    return best;
}
