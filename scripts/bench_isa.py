#!/usr/bin/env python3
"""Build and run the existing ArcFlare-only quick sweep for a native ISA profile."""

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = "fashion-mnist-784-euclidean"
PROFILES = ("auto", "vnni", "avx512", "avx2", "sse2", "neon", "non-simd")

# Linux CPU flag names (e.g. abm = LZCNT, pni = SSE3). Linux exposes AVX/AVX-512
# only with the requisite OS register-state support. Check more than just the
# ArcFlare intrinsics: -march also permits GCC/Clang to emit these instructions.
HASWELL = frozenset(
    """
    avx avx2 fma f16c bmi1 bmi2 abm movbe popcnt cx16 lahf_lm pni ssse3 sse4_1 sse4_2
    fsgsbase pclmulqdq rdrand xsave xsaveopt
""".split()
)
SKYLAKE_AVX512 = HASWELL | frozenset(
    """
    avx512f avx512dq avx512cd avx512bw avx512vl adx aes clflushopt clwb
    3dnowprefetch rdseed xsavec xsaves
""".split()
)
ICELAKE = SKYLAKE_AVX512 | frozenset(
    """
    avx512ifma avx512vbmi avx512_vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq
    gfni vaes vpclmulqdq rdpid sha_ni
""".split()
)
# Do not gate on platform/explicit-only facilities unused here (e.g. SGX,
# PCONFIG, INVPCID, PKU); Haswell HLE prefixes are safe to ignore on older CPUs.
REQUIREMENTS = {
    "x86_64": {
        "vnni": ICELAKE,
        "avx512": SKYLAKE_AVX512,
        "avx2": HASWELL,
        "sse2": frozenset({"sse2"}),
        "non-simd": frozenset(),
    },
    "aarch64": {"neon": frozenset({"fp", "asimd"}), "non-simd": frozenset({"fp"})},
}


class Unavailable(RuntimeError):
    """This profile cannot run natively on this host."""


def read_cpu_flags(cpuinfo, arch):
    key = {"x86_64": "flags", "aarch64": "Features"}[arch]
    cpu_fields = {"processor", key}
    flags = {}
    blocks = re.split(r"\n\s*\n", cpuinfo.strip())
    for i, block in enumerate(blocks):
        if not block:
            continue
        fields = {}
        for line in block.splitlines():
            name, sep, value = line.partition(":")
            name = name.strip()
            if (
                not sep
                or not name
                or name in fields
                or (name.split()[0] in cpu_fields and name not in cpu_fields)
            ):
                raise ValueError(f"/proc/cpuinfo: malformed or duplicate field: {line!r}")
            fields[name] = value.strip()
        if fields.keys().isdisjoint(cpu_fields):
            # Some ARM kernels append board metadata after the last CPU.
            if (
                arch == "aarch64"
                and flags
                and i == len(blocks) - 1
                and fields.keys() <= {"Hardware", "Revision", "Serial", "Model"}
                and all(fields.values())
            ):
                continue
            raise ValueError("/proc/cpuinfo: unrecognized block without processor fields")
        cpu = fields.get("processor", "")
        if not re.fullmatch(r"[0-9]+", cpu) or int(cpu) in flags:
            raise ValueError(f"/proc/cpuinfo: invalid or duplicate processor ID {cpu!r}")
        features = fields.get(key, "").split()
        unique = set(features)
        if not features or any(
            not re.fullmatch(r"[0-9_]*[a-z][a-z0-9_]*", flag) for flag in unique
        ):
            raise ValueError(f"/proc/cpuinfo: missing or malformed {key} for processor {cpu}")
        if len(unique) != len(features):
            raise ValueError(f"/proc/cpuinfo: duplicate {key} for processor {cpu}")
        flags[int(cpu)] = unique
    if not flags:
        raise ValueError("/proc/cpuinfo: no processor records")
    # A benchmark can move between CPUs. Require each feature on every CPU.
    return set.intersection(*flags.values())


def detect_host():
    arch = platform.machine().lower()
    if platform.system() != "Linux" or arch not in REQUIREMENTS:
        raise Unavailable(
            f"unsupported host: {platform.system()} {arch} (need Linux x86-64 or AArch64)"
        )
    return arch, read_cpu_flags(Path("/proc/cpuinfo").read_text(encoding="utf-8"), arch)


def select_profile(requested, arch, flags):
    profiles = REQUIREMENTS.get(arch, {})
    if requested == "auto":
        for isa, required in profiles.items():
            if required <= flags:
                return isa
        raise Unavailable(f"no supported profile on {arch} (need scalar FP for AArch64)")
    if requested not in profiles:
        raise Unavailable(f"{requested} is not supported on {arch}")
    if missing := profiles[requested] - flags:
        raise Unavailable(f"{requested} on {arch}: missing CPU flags: {', '.join(sorted(missing))}")
    return requested


def build_options(isa, arch):
    if isa not in ("sse2", "non-simd"):
        return {
            "vnni": "icelake-server",
            "avx512": "skylake-avx512",
            "avx2": "haswell",
            "neon": "armv8-a+simd",
        }[isa], []
    if isa == "sse2":
        return "x86-64", ["-mno-avx"]
    # GCC and Clang accept both -fno-tree-* spellings. Keep normal scalar FP/ABI.
    flags = ["-fno-tree-vectorize", "-fno-tree-slp-vectorize", "-DARCFLARE_DISABLE_SIMD"]
    if arch == "x86_64":
        # Clang can lower scalar casts to packed SSE (including subpd) even
        # without vectorizers. Trapping-math keeps those conversions scalar.
        return "x86-64", flags + ["-mno-avx", "-ftrapping-math"]
    return "armv8-a+nosimd", flags


def build_targets(build_dir, march, flags, jobs, is_set):
    subprocess.run(
        [
            "cmake",
            "-S",
            str(ROOT),
            "-B",
            str(build_dir),
            "-G",
            "Unix Makefiles",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DARCFLARE_BUILD_TESTS=ON",
            "-DARCFLARE_BUILD_CLI=ON",
            f"-DARCFLARE_MARCH={march}",
            f"-DARCFLARE_DISABLE_SIMD={'ON' if '-DARCFLARE_DISABLE_SIMD' in flags else 'OFF'}",
            f"-DCMAKE_CXX_FLAGS:STRING={' '.join(flags)}",
            "-DCMAKE_CXX_FLAGS_RELEASE:STRING=-O3 -DNDEBUG",
        ],
        check=True,
    )
    targets = ["bench_set_index"] if is_set else ["arcflare_cli", "build_index", "graft_hnsw_graph"]
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", str(jobs), "--target", *targets],
        check=True,
    )


INSN = re.compile(
    r"^[ \t]*[0-9a-f]+:[ \t]+"
    r"(?:((?:[0-9a-f]{2} )*[0-9a-f]{2}|[0-9a-f]{8})[ \t]+)?"
    r"([a-z][\w.]*|\(bad\))(?:[ \t]+(.*))?$"
)
X86_PREFIX = re.compile(
    r"^(?:(?:addr(?:16|32)|data16|rep(?:z|nz|e|ne)?|lock|"
    r"bnd|notrack|[cdefgs]s|rex(?:\.[wrxb]+)?)[ \t]+)+"
)
# XMM operands alone do not distinguish scalar FP from packed operations.
# Allow scalar FP, ABI moves and bit masks (used for scalar sign/abs/zeroing).
SCALAR_SSE = re.compile(
    r"(?:add|sub|mul|div|sqrt|min|max|rcp|rsqrt|round|u?comi|cmp[a-z]*)s[sd]"
    r"|cvtt?(?:si2s[sd][lq]?|s[sd]2si[lq]?|ss2sd|sd2ss)"
)
SSE_DATA = re.compile(
    r"mov(?:[dq]|s[sd]|[alhu]p[sd]|[lh][hl]ps|dq[au])"
    # Lane placement/extraction and shuffles can be used for scalar ABI data.
    r"|p(?:extr|insr)[bwdq]|extractps|insertps"
    r"|pshuf(?:[bdw]|[hl]w)|shufp[sd]|palignr"
    r"|unpck[lh]p[sd]|punpck[lh](?:bw|wd|dq|qdq)"
    # These shift bytes across the whole XMM register, not bits within lanes.
    r"|pslldq|psrldq"
    r"|(?:andn?|or|xor)p[sd]|p(?:andn?|or|xor)"
)
XMM_MMX = re.compile(r"%(?:xmm(?:[12]\d|3[01]|\d)|mm[0-7])\b")
YMM = re.compile(r"%ymm(?:[12]\d|3[01]|\d)\b")
ZMM = re.compile(r"%zmm(?:[12]\d|3[01]|\d)\b")
# EVEX can encode ordinary XMM/YMM mnemonics without printing any mask.
X86_EVEX = re.compile(r"(?:(?:26|2e|36|3e|64|65|66|67|f0|f2|f3) )*62(?: |$)")
X86_OPMASK = re.compile(r"%k[0-7]\b|\{k[0-7]\}")
X86_AVX512_ONLY = re.compile(r"vpternlog[dq]|kmov[bwdq]")
X86_VNNI = re.compile(r"vpdp(?:busd|busds|wssd|wssds)")
ARM_VREG = r"\bv(?:[12]\d|3[01]|\d)\b"
ARM_VECTOR = re.compile(ARM_VREG + r"\.(?:1|2|4|8|16)[bhsd]\b")
ARM_ASIMD_REG = re.compile(ARM_VREG)
# Positive NEON evidence requires arithmetic, not just a whole-vector operand.
NEON_ARITH = frozenset(
    """
    add addp addv sub mul mla mls sdot udot fadd faddp fsub fmul fmla fmls fdiv
    fmax fmin fmaxnm fminnm saddl uaddl smull umull smlal umlal
    saddlv uaddlv smaxv umaxv sminv uminv fmaxv fminv fmaxnmv fminnmv
    sqadd uqadd sqsub uqsub sqdmulh sqrdmulh
""".split()
)


def parse_disassembly(text, arch):
    """Count features in machine instructions, not archive headers or annotations."""
    fmt = {"x86_64": "elf64-x86-64", "aarch64": "elf64-littleaarch64"}[arch]
    if not re.search(rf"file format[ \t]+{fmt}$", text, re.MULTILINE):
        raise RuntimeError(f"expected {fmt} archive disassembly")
    insns = ymm = zmm = avx = avx512 = vnni = neon = asimd = packed_sse = 0
    for line in text.splitlines():
        match = INSN.match(line)
        if not match:
            continue
        insns += 1
        raw, mnemonic, operands = match.groups()
        operands = operands or ""
        if arch == "x86_64":
            if operands:
                instruction = f"{mnemonic} {operands}"
                if prefix := X86_PREFIX.match(instruction):
                    mnemonic, operands = (instruction[prefix.end() :].split(maxsplit=1) + ["", ""])[
                        :2
                    ]
            operands = re.split(r"[<#]", operands, maxsplit=1)[0].strip()
            if XMM_MMX.search(operands):
                # pcmpeqd %xmm0,%xmm0 (and siblings) materializes an all-ones mask.
                src, _, dst = operands.partition(",")
                mask = re.fullmatch(r"pcmpeq[bwdq]", mnemonic) and src.strip() == dst.strip()
                packed_sse += not (
                    mask or SCALAR_SSE.fullmatch(mnemonic) or SSE_DATA.fullmatch(mnemonic)
                )
            ymm += bool(YMM.search(operands))
            has_zmm = bool(ZMM.search(operands))
            zmm += has_zmm
            avx512 += bool(
                has_zmm
                or X86_EVEX.match(raw or "")
                or X86_OPMASK.search(operands)
                or X86_AVX512_ONLY.fullmatch(mnemonic)
            )
            avx += mnemonic.startswith("v") and mnemonic not in {"verr", "verw"}
            vnni += bool(X86_VNNI.fullmatch(mnemonic))
        else:
            operands = re.split(r"<|//", operands, maxsplit=1)[0]
            if ARM_VECTOR.search(operands):
                neon += mnemonic in NEON_ARITH
            # The A64 SIMD/FP encoding group also contains ASIMD instructions
            # with only scalar-looking registers. Exclude the scalar FP subgroup.
            word = int(raw, 16) if raw else 0
            asimd += bool(
                ARM_ASIMD_REG.search(operands)
                or (word & 0x0E000000 == 0x0E000000 and word & 0x7E000000 != 0x1E000000)
            )
    if not insns:
        raise RuntimeError("no instructions in archive disassembly")
    return ymm, zmm, avx, avx512, vnni, neon, asimd, packed_sse


def verify_disassembly(text, isa, arch):
    """Check the parsed instruction counts against the requested ISA profile."""
    ymm, zmm, avx, avx512, vnni, neon, asimd, packed_sse = parse_disassembly(text, arch)
    if isa == "avx2" and (not ymm or avx512):
        raise RuntimeError(
            f"expected YMM and no AVX-512 instructions; found YMM={ymm}, AVX-512={avx512}"
        )
    if isa == "avx512" and (not zmm or vnni):
        raise RuntimeError(f"expected ZMM and no VNNI instructions; found ZMM={zmm}, VNNI={vnni}")
    if isa == "vnni" and (not zmm or not vnni):
        raise RuntimeError(f"expected ZMM and VNNI instructions; found ZMM={zmm}, VNNI={vnni}")
    if isa == "sse2" and (avx or ymm or avx512 or not packed_sse):
        raise RuntimeError(
            f"expected packed SSE and no AVX instructions; found packed_sse={packed_sse}, AVX={avx}, YMM={ymm}, AVX-512={avx512}"
        )
    if isa == "neon" and not neon:
        raise RuntimeError("no NEON vector arithmetic found")
    if isa == "non-simd" and (avx or ymm or avx512):
        raise RuntimeError("unexpected AVX instructions in non-SIMD build")
    if isa == "non-simd" and asimd:
        raise RuntimeError(f"unexpected NEON (ASIMD) instructions in non-SIMD build: {asimd}")
    if isa == "non-simd" and packed_sse:
        raise RuntimeError(f"unexpected packed SSE operations in non-SIMD build: {packed_sse}")
    if arch == "aarch64":
        return f"NEON arithmetic={neon}"
    if isa == "vnni":
        return f"YMM={ymm}, ZMM={zmm}, VNNI={vnni}"
    if isa == "sse2":
        return f"YMM={ymm}, ZMM={zmm}, packed SSE operations={packed_sse}"
    return f"YMM={ymm}, ZMM={zmm}" + (
        f", packed SSE operations={packed_sse}" if isa == "non-simd" else ""
    )


def verify_archive(build_dir, isa, arch):
    archive = build_dir / "libarcflare.a"
    disasm = subprocess.run(
        ["objdump", "-d", "--wide", str(archive)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    ).stdout
    try:
        evidence = verify_disassembly(disasm, isa, arch)
    except RuntimeError as exc:
        raise RuntimeError(f"{archive}: {exc}") from exc
    print(f"[ISA] {archive}: {evidence}", flush=True)
    return evidence


def dataset_config(dataset):
    def require(package):
        try:
            return importlib.import_module(package)
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"cannot import {package}; install it for {sys.executable}: {exc}"
            ) from exc

    require("numpy")
    require("h5py")
    datasets = importlib.import_module("ci_compare_bench").DATASETS
    if dataset not in datasets:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {', '.join(sorted(datasets))}")
    cfg = datasets[dataset]
    if cfg["af"].get("mode") in {"sq4u", "fp16_hs"}:
        require("hnswlib")
    return cfg


def parse_finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite number in driver JSON: {token}")
    return value


def quick_sweep(cfg):
    """Return the driver's cfg mode token, parameter names and quick sweep points."""
    af = cfg["af"]
    sweeps = af["sweeps_quick"]
    if cfg.get("is_set"):
        return "SetIndex", ("ef",), [(int(ef),) for ef in sweeps]
    if af["mode"] == "fp16_hs":
        if int(af.get("perdim_sq8", 0)):
            # The driver omits rn when reranking is disabled.
            rn = max(0, int(af.get("rerank_n", 0)))
            return "pdsq8_hs", ("ef", "rn"), [(int(ef), rn) for ef in sweeps]
        return "fp16_hs", ("ef",), [(int(ef),) for ef in sweeps]
    if af["mode"] == "scantier_res":
        return "scantier_res", ("np", "sr"), [(int(np), int(sr)) for np, sr in sweeps]
    if af["mode"] == "sq4u":
        points = []
        for sw in sweeps:
            if not isinstance(sw, (tuple, list)):
                sw = (sw,)
            ef = int(sw[0])
            rn = int(sw[1] if len(sw) > 1 else af.get("rerank_n", 0))
            teps = float(sw[2]) if len(sw) > 2 else -1.0
            # The driver omits disabled values and prints enabled teps with :g.
            points.append((ef, max(0, rn), float(f"{teps:g}") if teps >= 0 else -1.0))
        label = "sq4u_hs_pf2" if int(af.get("pf2hop", 1)) else "sq4u_hs"
        return label, ("ef", "rn", "teps"), points
    raise ValueError(f"Unknown ArcFlare mode: {af['mode']}")


def parse_sweep_point(label, names):
    params = {}
    for token in label.split():
        key, sep, value = token.partition("=")
        if sep and key in names:
            if key in params:
                raise RuntimeError(f"duplicate ArcFlare sweep parameter {key!r}: {label!r}")
            params[key] = value
    params.setdefault("rn", "0")
    params.setdefault("teps", "-1")
    try:
        return tuple(
            parse_finite_float(params[k]) if k == "teps" else int(params[k]) for k in names
        )
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"invalid ArcFlare sweep config: {label!r}") from exc


def validate_report(path, dataset, cfg):
    report = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=parse_finite_float,
        parse_float=parse_finite_float,
    )
    if (
        not isinstance(report, dict)
        or report.get("dataset") != dataset
        or report.get("profile") != "quick"
    ):
        raise RuntimeError("driver did not report the requested dataset and quick sweep")
    engines = report.get("engines")
    af = engines.get("arcflare") if isinstance(engines, dict) else None
    if (
        not isinstance(af, dict)
        or af.get("skipped")
        or "error" not in af
        or af["error"] is not None
    ):
        raise RuntimeError(f"driver did not report ArcFlare success: {af!r}")
    rows = af.get("rows")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("driver reported no ArcFlare rows")
    expected_mode, names, expected = quick_sweep(cfg)
    if len(rows) != len(expected):
        raise RuntimeError(f"expected {len(expected)} ArcFlare quick sweep rows, got {len(rows)}")
    points = set()
    for row in rows:
        valid = isinstance(row, dict) and isinstance(row.get("cfg"), str) and row["cfg"].strip()
        if valid:
            rec, solo, batch = (row.get(k) for k in ("recall_annb", "qps_solo_1t", "qps_batch"))
            valid = (
                all(type(v) in (int, float) for v in (rec, solo, batch))
                and 0 <= rec <= 1
                and 0 < solo < float("inf")
                and 0 < batch < float("inf")
            )
        if not valid:
            raise RuntimeError(f"invalid ArcFlare row: {row!r}")
        label = row["cfg"]
        mode = label.split(maxsplit=1)[0]
        if mode != expected_mode:
            raise RuntimeError(
                f"ArcFlare cfg mode mismatch: expected {expected_mode!r}, got {mode!r}"
            )
        point = parse_sweep_point(label, names)
        if point in points:
            raise RuntimeError(f"duplicate ArcFlare sweep point: {label!r}")
        points.add(point)
    expected = set(expected)
    if points != expected:
        raise RuntimeError(
            f"ArcFlare quick sweep mismatch for {', '.join(names)}: "
            f"missing {sorted(expected - points)}, unexpected {sorted(points - expected)}"
        )
    return report


def render_report(report):
    label = {
        "vnni": "AVX-512 VNNI",
        "avx512": "AVX-512",
        "avx2": "AVX2",
        "sse2": "SSE2",
        "neon": "NEON",
        "non-simd": "non-SIMD",
    }[report["isa"]]
    af = report["engines"]["arcflare"]
    lines = [
        f"# ArcFlare quick benchmark: {report['dataset']}",
        "",
        f"Native ISA: **{label}** (`{report['arch']}`, `-march={report['target_march']}`).",
        f"Archive codegen: `{report['archive_codegen']}` (emitted code, not a query dispatch trace).",
        "Host capabilities in the JSON describe the host, not the build target.",
    ]
    threads = af.get("batch_threads")
    if type(threads) is int and threads > 0:
        lines.append(f"Batch threads: {threads}.")
    lines += [
        "",
        "| Config | ANN-Benchmarks recall@10 | Single-query QPS (1 thread) | Batch QPS |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in af["rows"]:
        cfg = " ".join(row["cfg"].split()).replace("\\", "\\\\").replace("|", r"\|")
        lines.append(
            f"| {cfg} | {row['recall_annb']:.4f} | {row['qps_solo_1t']:.1f} | {row['qps_batch']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def drive_arcflare(build_dir, dataset, data_dir, march, cfg):
    """Run the shared driver for ArcFlare only and return its validated report."""
    with tempfile.TemporaryDirectory(prefix="work-", dir=build_dir) as tmp:
        work = Path(tmp)
        driver_json = work / "driver.json"
        # The shared driver requires --out-md, but its comparison report is not published here.
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "ci_compare_bench.py"),
                "--dataset",
                dataset,
                "--engines",
                "arcflare",
                "--profile",
                "quick",
                "--build-dir",
                str(build_dir),
                "--data-dir",
                str(data_dir),
                "--work-dir",
                str(work),
                "--out-json",
                str(driver_json),
                "--out-md",
                str(work / "driver.md"),
            ],
            check=True,
            env={**os.environ, "ARCFLARE_MARCH": march},
        )
        return validate_report(driver_json, dataset, cfg)


def publish_reports(build_dir, dataset, report, isa, arch, march, evidence):
    """Stage both reports and publish them with one rename; returns the published directory."""
    results = build_dir / "results"
    results.mkdir(exist_ok=True)
    # Scratch cleanup is complete. Rename staging itself so no tree remains to clean on success.
    with tempfile.TemporaryDirectory(
        prefix=".run-", dir=results, ignore_cleanup_errors=True
    ) as stage:
        reports = Path(stage)
        report.update(isa=isa, arch=arch, target_march=march, archive_codegen=evidence)
        (reports / f"{dataset}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (reports / f"{dataset}.md").write_text(render_report(report), encoding="utf-8")
        published = results / reports.name.removeprefix(".")
        if os.path.lexists(published):
            raise FileExistsError(f"run directory already exists: {published}")
        reports.rename(published)  # Single same-filesystem publish while holding the build lock.
    return published


def run_driver(build_dir, dataset, data_dir, isa, arch, march, evidence, cfg):
    published = publish_reports(
        build_dir,
        dataset,
        drive_arcflare(build_dir, dataset, data_dir, march, cfg),
        isa,
        arch,
        march,
        evidence,
    )
    return published / f"{dataset}.json", published / f"{dataset}.md"


def run_benchmark(args, isa, arch):
    import fcntl  # Only the Linux benchmark path needs flock.

    if isa not in REQUIREMENTS.get(arch, {}):
        raise ValueError(f"expected a resolved ISA for {arch}: {isa!r}")
    for tool in ("cmake", "make", "objdump", "taskset"):
        if not shutil.which(tool):
            raise RuntimeError(f"required tool not found on PATH: {tool}")
    cfg = dataset_config(args.dataset)
    build_dir = ROOT / f"build-bench-{isa}"
    march, flags = build_options(isa, arch)
    # Lock the fixed per-ISA directory itself: no user-selected lockfile,
    # symlink following, or unlink/recreate window between waiters.
    build_dir.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(build_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        stat = os.fstat(fd)
        if stat.st_uid != os.geteuid() or stat.st_mode & 0o022:
            raise RuntimeError(f"unsafe build directory ownership or permissions: {build_dir}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        build_targets(build_dir, march, flags, args.jobs, bool(cfg.get("is_set")))
        evidence = verify_archive(build_dir, isa, arch)
        published = run_driver(
            build_dir, args.dataset, args.data_dir.resolve(), isa, arch, march, evidence, cfg
        )[0].parent
    finally:
        os.close(fd)
    if args.publish_path_file:
        # CI binds artifact upload to this exact directory, not a glob over the workspace.
        args.publish_path_file.write_text(f"{published.relative_to(ROOT)}\n", encoding="utf-8")
    print(f"[bench] Published: {published}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--isa", choices=PROFILES, default="auto", help="native ISA profile (default: auto)"
    )
    parser.add_argument(
        "--check", action="store_true", help="check CPU only; exit 77 if unavailable"
    )
    parser.add_argument(
        "--dataset", default=DEFAULT_DATASET, help=f"driver dataset (default: {DEFAULT_DATASET})"
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="parallel build jobs (default: 4; not query threads)"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / ".cache" / "bench-isa" / "data",
        help="HDF5 cache directory (default: .cache/bench-isa/data in the repo)",
    )
    parser.add_argument(
        "--publish-path-file",
        type=Path,
        help="write the published report directory (relative to the repo) to this file",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        arch, flags = detect_host()
        isa = select_profile(args.isa, arch, flags)
        march, _ = build_options(isa, arch)
        print(f"[ISA] {args.isa} -> {isa} ({arch}, -march={march})", flush=True)
        if not args.check:
            run_benchmark(args, isa, arch)
    except Unavailable as exc:
        print(f"[bench] profile unavailable: {exc}", file=sys.stderr)
        return 77 if args.check else 1
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"[bench] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
