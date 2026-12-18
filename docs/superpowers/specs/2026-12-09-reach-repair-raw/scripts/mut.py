import subprocess, sys
SRC = "src/GraphRepair.cpp"
orig = open(SRC).read()
muts = [
 ("no-parent-protection", "if (x < N && parent[x] == w) continue;  // BFS-parent edge: protected", "/* removed */"),
 ("skip-rpq-rebuild", "if (has_routing_pq_ && !routing_pq_codes_.empty())\n        g.buildRoutingPQ", "if (false)\n        g.buildRoutingPQ"),
 ("early-return-when-unreached", "if (st.unreached_before == 0) return st;", "if (st.unreached_before == 0 || true) return st;"),
 ("count-tombstones", "if (g.isTombstone(i)) continue;\n        ++live;", "++live;"),
 ("ignore-overflow-in-bfs", "        for (uint32_t x : g.getOverflow(v)) f(x);\n    }, g, seen, parent, nullptr);\n}", "    }, g, seen, parent, nullptr);\n}"),
 ("no-round-limit-check", "if (max_rounds < 1) throw std::invalid_argument(\"repairReachability: max_rounds must be >= 1\");", ""),
 ("drop-cap", "if (row.size() < cap) {", "if (true) {"),
 ("sources-include-tombstones", "if (w >= N || !source_ok[w] || g.isTombstone(w)) continue;", "if (w >= N || !source_ok[w]) continue;"),
 ("no-pass2", "if (g.isTombstone(v) || seen[v]) continue;\n            std::vector<std::pair<float, uint32_t>> cand;", "continue;\n            std::vector<std::pair<float, uint32_t>> cand;"),
]
for name, a, b in muts:
    assert orig.count(a) == 1, (name, orig.count(a))
    open(SRC, "w").write(orig.replace(a, b))
    r = subprocess.run("cmake --build build-new --target test_reach_repair -j12 2>&1 | grep -E ' error ' ; build-new/tests/test_reach_repair 2>&1 | grep -E 'FAIL|all passed' | head -3", shell=True, capture_output=True, text=True)
    out = r.stdout.strip().replace("\n", " | ")
    print(f"{name}: {'KILLED' if 'FAIL' in out or 'error' in out else 'SURVIVED'}  {out[:160]}", flush=True)
open(SRC, "w").write(orig)
