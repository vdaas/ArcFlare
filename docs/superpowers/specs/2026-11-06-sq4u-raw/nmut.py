import sys, pathlib
# round-6 mutants (sidecar v3 payload hash / finite lo[]): exactly-once replacement in a scratch copy
root = pathlib.Path(sys.argv[1]); name = sys.argv[2]
IDX = "src/Index.cpp"
M = {
 "load_nohash": [(IDX, "                else if (ph != sq4uPayloadHash(", "                else if (false && ph != sq4uPayloadHash(")],
 "load_nofinite": [(IDX, '                else if (!std::all_of(lo.begin(), lo.end(), [](float v) { return std::isfinite(v); })) bad("non-finite lo[]");\n', '')],
 "hash_nolo": [(IDX, "    for (size_t i = 0; i < nlo; ++i) { uint32_t v; std::memcpy(&v, lo + i, 4); mix(v); }\n", "")],
 "hash_norec": [(IDX, "    for (size_t i = 0; i + 8 <= nrec; i += 8) { uint64_t v; std::memcpy(&v, rec + i, 8); mix(v); }\n", "")],
 "save_nohash": [(IDX, "        const uint64_t ph = sq4uPayloadHash(sq4u_lo_.data(), sq4u_lo_.size(), sq4u_rec_.data(), sq4u_rec_.size());", "        const uint64_t ph = 0;")],
 "load_ver2": [(IDX, "magic != 0x55345153u || ver != 3) bad", "magic != 0x55345153u || ver < 2) bad")],
}
for f, a, b in M[name]:
    p = root / f; s = p.read_text()
    c = s.count(a)
    if c != 1: print(f"MUTATION {name}: pattern count {c} in {f}", file=sys.stderr); sys.exit(2)
    p.write_text(s.replace(a, b))
print(f"applied {name}")
