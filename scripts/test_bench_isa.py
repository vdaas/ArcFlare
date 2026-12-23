"""Tests for the local benchmark launcher (no datasets or Python wheels needed)."""

import argparse
import contextlib
import io
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import bench_isa as bench


# Typical Linux flag names, rather than fixtures built from the implementation's sets.
HASWELL = set(
    """avx avx2 fma f16c bmi1 bmi2 abm movbe popcnt cx16 lahf_lm
                 pni ssse3 sse4_1 sse4_2 fsgsbase pclmulqdq rdrand xsave xsaveopt""".split()
)
ICELAKE = HASWELL | set(
    """avx512f avx512dq avx512cd avx512bw avx512vl avx512ifma
    avx512vbmi avx512_vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq gfni vaes
    vpclmulqdq adx aes clflushopt clwb 3dnowprefetch rdpid rdseed sha_ni xsavec xsaves""".split()
)


def x86(*lines):
    return "Index.cpp.o: file format elf64-x86-64\n" + "\n".join(lines)


def arm(*lines):
    return "Index.cpp.o: file format elf64-littleaarch64\n" + "\n".join(lines)


class Profiles(unittest.TestCase):
    def test_auto_x86_order_and_safe_baseline(self):
        for flags, expected in [
            (ICELAKE, "vnni"),
            (bench.SKYLAKE_AVX512, "avx512"),
            (HASWELL, "avx2"),
            ({"sse2"}, "sse2"),
            ({"avx2"}, "non-simd"),
            (set(), "non-simd"),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(bench.select_profile("auto", "x86_64", flags), expected)

    def test_explicit_does_not_fall_back(self):
        for feature in ("f16c", "fma", "bmi2", "avx", "abm", "movbe", "pclmulqdq"):
            with self.subTest(feature=feature), self.assertRaisesRegex(bench.Unavailable, feature):
                bench.select_profile("avx2", "x86_64", HASWELL - {feature})
        for feature in ("fma", "avx512dq", "avx512bw", "avx512vl", "adx"):
            with self.subTest(feature=feature), self.assertRaisesRegex(bench.Unavailable, feature):
                bench.select_profile("avx512", "x86_64", bench.SKYLAKE_AVX512 - {feature})
        for feature in ("avx512_vnni", "avx512vbmi", "avx512_vpopcntdq", "gfni", "vpclmulqdq"):
            with self.subTest(feature=feature), self.assertRaisesRegex(bench.Unavailable, feature):
                bench.select_profile("vnni", "x86_64", ICELAKE - {feature})
        self.assertEqual(bench.select_profile("avx2", "x86_64", ICELAKE), "avx2")
        self.assertEqual(bench.select_profile("avx512", "x86_64", ICELAKE), "avx512")
        self.assertEqual(bench.select_profile("sse2", "x86_64", {"sse2"}), "sse2")

    def test_arm_and_unsupported_arches(self):
        self.assertEqual(bench.select_profile("auto", "aarch64", {"fp", "asimd"}), "neon")
        self.assertEqual(bench.select_profile("auto", "aarch64", {"fp"}), "non-simd")
        for isa, arch, flags in [
            ("neon", "aarch64", {"fp"}),
            ("auto", "aarch64", set()),
            ("neon", "x86_64", ICELAKE),
            ("avx2", "aarch64", {"fp", "asimd"}),
            ("auto", "riscv64", set()),
        ]:
            with self.subTest(isa=isa, arch=arch), self.assertRaises(bench.Unavailable):
                bench.select_profile(isa, arch, flags)

    def test_cpuinfo_uses_intersection_and_exact_tokens(self):
        text = "processor : 0\nflags : avx avx2 fma\n\nprocessor : 1\nflags : avx avx2fake fma\n"
        self.assertEqual(bench.read_cpu_flags(text, "x86_64"), {"avx", "fma"})
        text = (
            "processor\t: 0\nBogoMIPS\t: 108.00\nFeatures\t: fp asimd evtstrm\nCPU implementer\t: 0x41\n"
            "\nHardware\t: BCM2835\nRevision\t: c03111\nSerial\t\t: 1000000012345678\n"
            "Model\t\t: Raspberry Pi 4 Model B Rev 1.1\n"
        )
        self.assertEqual(bench.read_cpu_flags(text, "aarch64"), {"fp", "asimd", "evtstrm"})

    def test_cpuinfo_allows_flags_starting_with_a_digit(self):
        text = "processor : 0\nflags : sse2 3dnowprefetch\n"
        self.assertEqual(bench.read_cpu_flags(text, "x86_64"), {"sse2", "3dnowprefetch"})

    def test_cpuinfo_errors_are_not_retryable(self):
        for arch, isa, key, valid_flags in [
            ("x86_64", "avx512", "flags", "sse2 avx2"),
            ("aarch64", "neon", "Features", "fp"),
        ]:
            valid = f"processor : 0\n{key} : {valid_flags}\n"
            for text in (
                "",
                f"{key} : {valid_flags}\n",
                "Hardware : test\n",
                "processor : 0\n",
                valid + "\nprocessor : 1\n",
                f"processor : 0\n{key} : \n",
                f"processor : 0\n{key} {valid_flags}\n",
                f"processor : 0\n{key} : {valid_flags}, other\n",
                f"processor : 0\n{key} : {valid_flags} 123\n",
                f"processor : 0\n{key} : {valid_flags} {valid_flags.split()[0]}\n",
                valid + f"\nprocessor=1\n{key}={valid_flags}\n",
                valid + "\n: unknown\n",
                valid + "\nunknown : value\n",
                valid + "\nHardware : test\nTypo : value\n",
                valid + "\nHardware :\n",
                "Hardware : test\n\n" + valid,
                valid + "\nHardware : test\n\n" + valid.replace(" : 0", " : 1", 1),
                valid + f"{key} : {valid_flags}\n",
                valid + "\n" + valid,
                f"processor : not-a-cpu\n{key} : {valid_flags}\n",
            ):
                for requested in (isa, "auto", "non-simd"):
                    with self.subTest(arch=arch, text=text, requested=requested):
                        self.check_cpuinfo(arch, requested, text, 1)
            self.check_cpuinfo(arch, isa, valid, 77)
            self.check_cpuinfo(arch, "auto", valid, 0)
        x86 = "processor : 0\nflags : sse2 avx2\n"
        self.check_cpuinfo("x86_64", "avx512", x86 + "\nprocessor=1\nflags=avx512f\n", 1)
        self.check_cpuinfo("x86_64", "auto", x86 + "\nHardware : test\n", 1)

    def test_cpuinfo_allows_empty_values_for_unrelated_x86_fields(self):
        text = "processor\t: 0\nmodel name\t: example CPU\nflags\t: sse2\nbugs\t\t:\npower management:\n"
        self.assertEqual(bench.read_cpu_flags(text, "x86_64"), {"sse2"})

    def check_cpuinfo(self, arch, isa, text, expected):
        with (
            patch.object(bench.platform, "system", return_value="Linux"),
            patch.object(bench.platform, "machine", return_value=arch),
            patch.object(Path, "read_text", return_value=text) as read,
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(bench.main(["--isa", isa, "--check"]), expected)
            read.assert_called_once_with(encoding="utf-8")

    def test_check_only_uses_host_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for isa, rc in [("auto", 0), ("avx2", 0), ("avx512", 77), ("neon", 77)]:
                with (
                    self.subTest(isa=isa),
                    patch.object(bench, "ROOT", root),
                    patch.object(bench, "detect_host", return_value=("x86_64", HASWELL)),
                    patch.object(bench, "run_benchmark") as run,
                    contextlib.redirect_stderr(io.StringIO()),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(bench.main(["--isa", isa, "--check"]), rc)
                    run.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])

    def test_non_check_unavailable_and_operational_error_are_not_77(self):
        with (
            patch.object(bench, "detect_host", return_value=("x86_64", set())),
            patch.object(bench, "run_benchmark") as run,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(bench.main(["--isa", "avx2"]), 1)
            run.assert_not_called()
        with (
            patch.object(bench, "detect_host", side_effect=OSError("cannot read CPU info")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(bench.main(["--check"]), 1)

    def test_build_flags(self):
        for isa, arch, march in [
            ("vnni", "x86_64", "icelake-server"),
            ("avx512", "x86_64", "skylake-avx512"),
            ("avx2", "x86_64", "haswell"),
            ("sse2", "x86_64", "x86-64"),
            ("neon", "aarch64", "armv8-a+simd"),
            ("non-simd", "x86_64", "x86-64"),
            ("non-simd", "aarch64", "armv8-a+nosimd"),
        ]:
            target, flags = bench.build_options(isa, arch)
            self.assertEqual(target, march)
            self.assertEqual("-mno-avx" in flags, isa in ("sse2", "non-simd") and arch == "x86_64")
            self.assertEqual("-ftrapping-math" in flags, isa == "non-simd" and arch == "x86_64")
            if isa == "non-simd":
                self.assertIn("-fno-tree-vectorize", flags)
                self.assertIn("-fno-tree-slp-vectorize", flags)
                self.assertIn("-DARCFLARE_DISABLE_SIMD", flags)
            elif isa == "sse2":
                self.assertEqual(flags, ["-mno-avx"])
            else:
                self.assertEqual(flags, [])


class Codegen(unittest.TestCase):
    def test_registers_must_be_instruction_operands(self):
        misleading = x86(
            "0000 <%ymm0_%zmm0>:",
            "   0: call 1234 <%ymm2>",
            "   5: mov %rax,%rbx # 1234 <%zmm7>",
            "   9: vmovups %ymm0foo,%ymm32",
        )
        for isa in ("avx2", "avx512", "vnni"):
            with self.subTest(isa=isa), self.assertRaises(RuntimeError):
                bench.verify_disassembly(misleading, isa, "x86_64")
        bench.verify_disassembly(x86("   0: vpmaddwd %ymm0,%ymm1,%ymm2"), "avx2", "x86_64")
        self.assertEqual(
            bench.verify_disassembly(x86("   0: vpaddd %zmm1,%zmm2,%zmm3"), "avx512", "x86_64"),
            "YMM=0, ZMM=1",
        )
        with self.assertRaises(RuntimeError):
            bench.verify_disassembly(
                x86("   0: vpdpbusd %zmm1,%zmm2,%zmm3{%k1}"), "avx512", "x86_64"
            )
        self.assertEqual(
            bench.verify_disassembly(
                x86("   0: vpdpbusd %zmm1,%zmm2,%zmm3{%k1}"), "vnni", "x86_64"
            ),
            "YMM=0, ZMM=1, VNNI=1",
        )
        self.assertEqual(
            bench.verify_disassembly(x86("   0: paddd %xmm0,%xmm1"), "sse2", "x86_64"),
            "YMM=0, ZMM=0, packed SSE operations=1",
        )
        with self.assertRaises(RuntimeError):
            bench.verify_disassembly(x86("   0: vpmaddwd %ymm0,%ymm1,%ymm2"), "sse2", "x86_64")
        with self.assertRaises(RuntimeError):
            bench.verify_disassembly(
                x86("   0: vpmaddwd %ymm0,%ymm1,%ymm2", "  5: vpaddd %zmm0,%zmm0,%zmm0"),
                "avx2",
                "x86_64",
            )

    def test_avx2_rejects_avx512_without_zmm_operands(self):
        ymm = "   0: vpmaddwd %ymm0,%ymm1,%ymm2"
        for insn in (
            "vpternlogd $0x96,%ymm2,%ymm1,%ymm0",
            "vpternlogq $0x96,%ymm2,%ymm1,%ymm0",
            "vpcmpeqd %ymm2,%ymm1,%k0",
            "kmovw %eax,%k0",
            "vpbroadcastd %xmm0,%ymm1{%k1}{z}",
            "vaddps %ymm2,%ymm1,%ymm0{k1}",
            "62 f1 74 28 58 c2\tvaddps %ymm2,%ymm1,%ymm0",
            "64 62 f1 74 28 58 00\tvaddps %fs:(%rax),%ymm1,%ymm0",
        ):
            with self.subTest(insn=insn), self.assertRaisesRegex(RuntimeError, "AVX-512"):
                bench.verify_disassembly(x86(ymm, f"   4: {insn}"), "avx2", "x86_64")
        # VEX comparisons, broadcasts, and bytes/annotations that only resemble EVEX are OK.
        bench.verify_disassembly(
            x86(
                ymm,
                "   4: vpcmpeqd %ymm2,%ymm1,%ymm0",
                "   8: vpbroadcastd %xmm0,%ymm1 # {%k1}",
                "   c: b8 62 00 00 00\tmov $0x62,%eax",
            ),
            "avx2",
            "x86_64",
        )

    def test_neon_needs_vector_arithmetic(self):
        misleading = arm(
            "0000 <fadd v0.4s,v1.4s>:",
            "   0: fadd s0,s0,s1",
            "   4: ldr q0,[x1]",
            "   8: fmul s0,s1,v2.s[0]",
            "   c: mov v0.16b,v1.16b",
            "  10: bl 1234 <fadd v0.4s,v1.4s>",
        )
        with self.assertRaises(RuntimeError):
            bench.verify_disassembly(misleading, "neon", "aarch64")
        self.assertEqual(
            bench.verify_disassembly(arm("   0: fmla v0.4s, v1.4s, v2.4s"), "neon", "aarch64"),
            "NEON arithmetic=1",
        )
        with self.assertRaisesRegex(RuntimeError, "NEON"):
            bench.verify_disassembly(misleading, "non-simd", "aarch64")
        with self.assertRaises(RuntimeError):
            bench.verify_disassembly(arm("   0: fmla v0.4s, v1.4s, v2.4s"), "non-simd", "aarch64")

    def test_arm_structure_moves_and_lane_shuffles_are_not_vector_arithmetic(self):
        text = arm(
            "   0: st1 {v0.4s}, [x0]",
            "   4: ld1 {v1.4s}, [x0]",
            "   8: st2 {v0.4s, v1.4s}, [x1]",
            "   c: ld3 {v0.4s-v2.4s}, [x0]",
            "  10: ld4r {v0.4s-v3.4s}, [x0]",
            "  14: dup v1.4s, w0",
            "  18: ext v0.16b, v1.16b, v2.16b, #4",
            "  1c: zip1 v0.4s, v1.4s, v2.4s",
            "  20: tbl v0.16b, {v1.16b}, v2.16b",
        )
        with self.assertRaisesRegex(RuntimeError, "NEON"):
            bench.verify_disassembly(text, "non-simd", "aarch64")
        with self.assertRaisesRegex(RuntimeError, "no NEON vector arithmetic"):
            bench.verify_disassembly(text, "neon", "aarch64")

    def test_arm_scalar_gate_allows_fp_but_rejects_scalar_asimd_encodings(self):
        for insn in (
            "1e222820\tfadd s0,s1,s2",
            "1e620820\tfmul d0,d1,d2",
            "fadd d0,d1,d2",
            "fmul s0,s1,s2",
            "ldr q0,[x1]",
        ):
            with self.subTest(insn=insn):
                bench.verify_disassembly(arm(f"   0: {insn}"), "non-simd", "aarch64")
        for insn in (
            "fmul s0,s1,v2.s[0]",
            "fmul d0,d1,v2.d[1]",
            "5ee20c20\tsqadd d0,d1,d2",
            "5e22dc20\tfmulx s0,s1,s2",
            "mov v0.16b,v1.16b",
            "ld1 {v1.4s}, [x0]",
        ):
            with self.subTest(insn=insn), self.assertRaisesRegex(RuntimeError, "NEON"):
                bench.verify_disassembly(arm(f"   0: {insn}"), "non-simd", "aarch64")

    def test_neon_gate_checks_whole_vector_sources_and_saturating_arithmetic(self):
        for insn in ("addv s0, v1.4s", "sqadd v0.4s, v1.4s, v2.4s", "uqsub v0.8h, v1.8h, v2.8h"):
            text = arm(f"   0: {insn}")
            with self.subTest(insn=insn):
                bench.verify_disassembly(text, "neon", "aarch64")
                with self.assertRaisesRegex(RuntimeError, "NEON"):
                    bench.verify_disassembly(text, "non-simd", "aarch64")
        for insn in ("sqxtn v0.4h, v1.4s", "ushr v0.4s, v1.4s, #3", "eor v0.16b,v1.16b,v2.16b"):
            with self.subTest(insn=insn), self.assertRaisesRegex(RuntimeError, "NEON"):
                bench.verify_disassembly(arm(f"   0: {insn}"), "non-simd", "aarch64")
        bench.verify_disassembly(
            arm("   0: bl 0 <addv s0,v1.4s>", "   4: fadd s0,s1,s2 // v1.4s"), "non-simd", "aarch64"
        )

    def test_scalar_sse_ok_but_no_avx_and_no_missing_disassembly(self):
        self.assertEqual(
            bench.verify_disassembly(x86("   0: addss %xmm0,%xmm1"), "non-simd", "x86_64"),
            "YMM=0, ZMM=0, packed SSE operations=0",
        )
        for text in (
            x86("   0: vaddss %xmm0,%xmm1,%xmm2"),
            x86("   0: vunpcklps %xmm0,%xmm1,%xmm2"),
            x86("   0: vpslldq $0x4,%xmm0,%xmm1"),
            x86(),
            arm("   0: nop"),
            "",
        ):
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                bench.verify_disassembly(text, "non-simd", "x86_64")

    def test_scalar_gate_rejects_packed_float_and_int_operations(self):
        for mnemonic in (
            "addps",
            "subpd",
            "mulps",
            "sqrtpd",
            "maxps",
            "cmpltps",
            "paddd",
            "psubusb",
            "pmaddwd",
            "pminub",
            "psadbw",
            "psllw",
            "psrld",
            "psraw",
            "pavgw",
            "pcmpeqd",
            "pcmpgtd",
            "cvtdq2ps",
            "cvttps2dq",
            "packssdw",
            "packsswb",
            "packusdw",
            "packuswb",
            "pmovsxbw",
            "pmovzxdq",
            "data16 addpd",
        ):
            with (
                self.subTest(mnemonic=mnemonic),
                self.assertRaisesRegex(RuntimeError, "packed SSE"),
            ):
                bench.verify_disassembly(x86(f"   0: {mnemonic} %xmm0,%xmm1"), "non-simd", "x86_64")

    def test_scalar_gate_allows_abi_moves_and_ignores_labels_and_addresses(self):
        harmless = x86(
            "00000000 <addps>:",
            "    beef: movsd %xmm0,%xmm1",
            "    cafe: movaps %xmm0,0x10(%rsp)",
            "    a: movdqa %xmm0,%xmm1",
            "    b: subss %xmm0,%xmm1 # 0 <paddd>",
            "    c: call add <subpd>",
            "    d: jmp abc <addps+0x10>",
            "    e: add $0x1,%eax",
            "    f: xorps %xmm0,%xmm0",
            "    10: pcmpeqd %xmm0,%xmm0",
            "    14: cvtsi2ssq (%rax),%xmm2",
            "    18: cvttsd2si %xmm0,%rax",
            "    1c: andpd (%rax),%xmm1",
            "    20: pxor %xmm1,%xmm1",
            "    24: unpcklps %xmm1,%xmm0",
            "    28: pextrw $0x1,%xmm0,%eax",
            "    2c: pinsrw $0x1,%eax,%xmm0",
            "    30: pshufd $0x55,%xmm0,%xmm1",
            "    34: pshuflw $0x55,%xmm0,%xmm1",
            "    38: shufpd $0x1,%xmm1,%xmm0",
            "    3c: punpckhqdq %xmm1,%xmm0",
            "    40: pslldq $0x4,%xmm0",
            "    45: psrldq $0x8,%xmm1",
        )
        bench.verify_disassembly(harmless, "non-simd", "x86_64")


class Pipeline(unittest.TestCase):
    def test_publish_path_file_names_the_exact_published_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            published = root / "build-bench-avx2" / "results" / "run-abc"
            args = argparse.Namespace(
                dataset=bench.DEFAULT_DATASET,
                jobs=2,
                data_dir=Path("data"),
                publish_path_file=root / "published",
            )
            with (
                patch.object(bench, "ROOT", root),
                patch.object(bench.shutil, "which", return_value="available"),
                patch.object(bench, "dataset_config", return_value=self.cfg),
                patch.object(bench, "build_targets"),
                patch.object(bench, "verify_archive", return_value="YMM=1"),
                patch.object(
                    bench, "run_driver", return_value=(published / "a.json", published / "a.md")
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                bench.run_benchmark(args, "avx2", "x86_64")
            self.assertEqual(
                (root / "published").read_text(encoding="utf-8"),
                "build-bench-avx2/results/run-abc\n",
            )

    cfg = {"af": {"mode": "sq4u", "sweeps_quick": [(16, 24, -1.0), (20, 28, -1.0)]}}

    def test_codegen_failure_prevents_driver_run(self):
        args = argparse.Namespace(
            dataset=bench.DEFAULT_DATASET, jobs=2, data_dir=Path("data"), publish_path_file=None
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bench, "ROOT", Path(tmp)),
            patch.object(bench.shutil, "which", return_value="available"),
            patch.object(bench, "dataset_config", return_value=self.cfg),
            patch.object(bench, "build_targets") as compile_targets,
            patch.object(bench, "run_driver") as driver,
            patch.dict(os.environ, {"LC_ALL": "fr_FR.UTF-8", "PATH": "/example/bin"}),
            patch.object(
                bench.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "objdump")
            ) as dump,
        ):
            build = Path(tmp) / "build-bench-non-simd"
            with self.assertRaises(subprocess.CalledProcessError):
                bench.run_benchmark(args, "non-simd", "x86_64")
            compile_targets.assert_called_once_with(
                build, *bench.build_options("non-simd", "x86_64"), 2, False
            )
            self.assertEqual(dump.call_args.args[0][-1], str(build / "libarcflare.a"))
            self.assertTrue(dump.call_args.kwargs["check"])
            self.assertEqual(dump.call_args.kwargs.get("env", {}).get("LC_ALL"), "C")
            self.assertEqual(dump.call_args.kwargs["env"]["PATH"], "/example/bin")
            self.assertEqual(os.environ["LC_ALL"], "fr_FR.UTF-8")
            driver.assert_not_called()

    def test_build_lock_covers_configure_verification_and_directory_rename(self):
        args = argparse.Namespace(
            dataset=bench.DEFAULT_DATASET, jobs=2, data_dir=Path("data"), publish_path_file=None
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = root / "build-bench-avx2"
            build.mkdir()
            other = root / "build-bench-non-simd"
            other.mkdir()
            stages = []
            work_dirs = []
            rows = [
                dict(Driver.row, cfg="sq4u_hs_pf2 ef=16 rn=24"),
                dict(Driver.row, cfg="sq4u_hs_pf2 ef=20 rn=28"),
            ]

            def try_lock(path):
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd)

            def assert_locked(stage):
                with self.assertRaises(BlockingIOError):
                    try_lock(build)
                try_lock(other)
                stages.append(stage)

            def driver(cmd, **kwargs):
                assert_locked("driver")
                work = Path(cmd[cmd.index("--work-dir") + 1])
                self.assertEqual(work.parent, build)
                self.assertTrue(work.is_dir())
                work_dirs.append(work)
                report = {
                    "dataset": args.dataset,
                    "profile": "quick",
                    "engines": {"arcflare": {"rows": rows, "error": None}},
                }
                Path(cmd[cmd.index("--out-json") + 1]).write_text(
                    json.dumps(report), encoding="utf-8"
                )

            rename = Path.rename

            def publish(path, target):
                assert_locked("publish")
                self.assertTrue(path.is_dir())
                self.assertEqual(
                    set(p.name for p in path.iterdir()),
                    {f"{args.dataset}.json", f"{args.dataset}.md"},
                )
                self.assertEqual(path.parent, target.parent)
                self.assertEqual(target.parent, build / "results")
                self.assertTrue(path.name.startswith("."))
                self.assertFalse(target.name.startswith("."))
                self.assertEqual(list(target.parent.iterdir()), [path])
                self.assertTrue(work_dirs)
                self.assertTrue(all(not work.exists() for work in work_dirs))
                return rename(path, target)

            with (
                patch.object(bench, "ROOT", root),
                patch.object(bench.shutil, "which", return_value="available"),
                patch.object(bench, "dataset_config", return_value=self.cfg),
                patch.object(
                    bench, "build_targets", side_effect=lambda *a: assert_locked("build")
                ) as build_targets,
                patch.object(
                    bench,
                    "verify_archive",
                    side_effect=lambda *a: assert_locked("verify") or "YMM=1",
                ),
                patch.object(bench.subprocess, "run", side_effect=driver),
                patch.object(Path, "rename", publish),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                bench.run_benchmark(args, "avx2", "x86_64")
                self.assertEqual(stages, ["build", "verify", "driver", "publish"])
                try_lock(build)
                published = list((build / "results").iterdir())
                rows[1] = dict(rows[1], cfg="sq4u_hs_pf2 ef=20 rn=29")
                with self.assertRaisesRegex(RuntimeError, "ArcFlare quick sweep mismatch"):
                    bench.run_benchmark(args, "avx2", "x86_64")
                self.assertEqual(list((build / "results").iterdir()), published)
                try_lock(build)
                rows.pop()
                with self.assertRaisesRegex(
                    RuntimeError, "expected 2 ArcFlare quick sweep rows, got 1"
                ):
                    bench.run_benchmark(args, "avx2", "x86_64")
                self.assertEqual(list((build / "results").iterdir()), published)
                try_lock(build)
                build_targets.side_effect = RuntimeError("configure failed")
                with self.assertRaisesRegex(RuntimeError, "configure failed"):
                    bench.run_benchmark(args, "avx2", "x86_64")
                try_lock(build)

    def test_build_lock_rejects_untrusted_build_dir(self):
        args = argparse.Namespace(
            dataset=bench.DEFAULT_DATASET, jobs=2, data_dir=Path("data"), publish_path_file=None
        )
        for symlink in (True, False):
            with self.subTest(symlink=symlink), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                build = root / "build-bench-avx2"
                if symlink:
                    build.symlink_to(root, target_is_directory=True)
                else:
                    build.mkdir()
                    build.chmod(0o775)
                with (
                    patch.object(bench, "ROOT", root),
                    patch.object(bench.shutil, "which", return_value="available"),
                    patch.object(bench, "dataset_config", return_value=self.cfg),
                    patch.object(bench, "build_targets") as build_targets,
                ):
                    with self.assertRaises((OSError, RuntimeError)):
                        bench.run_benchmark(args, "avx2", "x86_64")
                    build_targets.assert_not_called()


class Driver(unittest.TestCase):
    row = {"cfg": "fp16_hs ef=16", "recall_annb": 0.95, "qps_solo_1t": 12, "qps_batch": 34}
    cfg = {"af": {"mode": "fp16_hs", "sweeps_quick": [16]}}

    @staticmethod
    def report(rows):
        return {
            "dataset": "fashion",
            "profile": "quick",
            "engines": {"arcflare": {"rows": rows, "error": None}},
        }

    def test_only_fresh_successful_reports_are_published(self):
        for mode in (
            "ok",
            "missing",
            "no_md",
            "empty_md",
            "invalid_json",
            "empty_rows",
            "error",
            "skipped",
            "bad_row",
            "bad_dataset",
            "nonzero",
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                result_dir = root / "results"
                result_dir.mkdir()
                old = result_dir / "run-old"
                old.mkdir()
                for ext in ("json", "md"):
                    (old / f"fashion.{ext}").write_text("old result", encoding="utf-8")

                def driver(cmd, **kwargs):
                    self.assertEqual(cmd[cmd.index("--engines") + 1], "arcflare")
                    self.assertEqual(cmd[cmd.index("--profile") + 1], "quick")
                    self.assertEqual(Path(cmd[cmd.index("--build-dir") + 1]), root)
                    self.assertEqual(kwargs["env"]["ARCFLARE_MARCH"], "haswell")
                    work = Path(cmd[cmd.index("--work-dir") + 1])
                    self.assertEqual(work.parent, root)
                    (work / "index.bin").write_bytes(b"not a report")
                    if mode == "missing":
                        return
                    engine = {
                        "error": "failure" if mode == "error" else None,
                        "skipped": mode == "skipped",
                        "rows": [self.row],
                    }
                    if mode == "empty_rows":
                        engine["rows"] = []
                    if mode == "bad_row":
                        engine["rows"] = [dict(self.row, qps_batch=-1)]
                    result = {
                        "engines": {"arcflare": engine},
                        "profile": "quick",
                        "dataset": "wrong" if mode == "bad_dataset" else "fashion",
                    }
                    Path(cmd[cmd.index("--out-json") + 1]).write_text(
                        "invalid" if mode == "invalid_json" else json.dumps(result),
                        encoding="utf-8",
                    )
                    if mode != "no_md":
                        Path(cmd[cmd.index("--out-md") + 1]).write_text(
                            ""
                            if mode == "empty_md"
                            else "# AVX-512\nWARNING: AVX-512 not verified\n",
                            encoding="utf-8",
                        )
                    if mode == "nonzero":
                        self.assertTrue(kwargs["check"])
                        raise subprocess.CalledProcessError(77, cmd)

                with patch.object(bench.subprocess, "run", side_effect=driver):
                    if mode in ("ok", "no_md", "empty_md"):
                        args = (
                            root,
                            "fashion",
                            root,
                            "avx2",
                            "x86_64",
                            "haswell",
                            "YMM=7",
                            self.cfg,
                        )
                        out_json, out_md = bench.run_driver(*args)
                        self.assertEqual(out_json.parent.parent, result_dir)
                        self.assertEqual(out_md.parent, out_json.parent)
                        self.assertEqual(
                            (out_json.name, out_md.name), ("fashion.json", "fashion.md")
                        )
                        self.assertEqual(set(out_json.parent.iterdir()), {out_json, out_md})
                        other_json, other_md = bench.run_driver(*args)
                        self.assertNotEqual(other_json.parent, out_json.parent)
                        self.assertEqual(set(other_json.parent.iterdir()), {other_json, other_md})
                        self.assertEqual(
                            set(result_dir.iterdir()), {old, out_json.parent, other_json.parent}
                        )
                        report = json.loads(out_json.read_text(encoding="utf-8"))
                        self.assertEqual(report["isa"], "avx2")
                        self.assertIn("AVX2", out_md.read_text(encoding="utf-8"))
                        self.assertNotIn("WARNING", out_md.read_text(encoding="utf-8"))
                    else:
                        with self.assertRaises(
                            (OSError, ValueError, RuntimeError, subprocess.CalledProcessError)
                        ):
                            bench.run_driver(
                                root,
                                "fashion",
                                root,
                                "avx2",
                                "x86_64",
                                "haswell",
                                "YMM=7",
                                self.cfg,
                            )
                        self.assertEqual(list(result_dir.iterdir()), [old])
                self.assertEqual(list(root.iterdir()), [result_dir])
                for ext in ("json", "md"):
                    self.assertEqual(
                        (old / f"fashion.{ext}").read_text(encoding="utf-8"), "old result"
                    )

    def test_rejects_duplicate_or_extra_points(self):
        two_points = {"af": {"mode": "fp16_hs", "sweeps_quick": [16, 20]}}
        cases = [
            ("fp16_hs ef=16", two_points, "duplicate ArcFlare sweep point"),
            (" fp16_hs ef=016 ", two_points, "duplicate ArcFlare sweep point"),
            ("fp16_hs ef=20 ef=21", two_points, "duplicate ArcFlare sweep parameter"),
            ("fp16_hs np=20", two_points, "invalid ArcFlare sweep config"),
            ("fp16_hs ef=20", self.cfg, "expected 1 ArcFlare quick sweep rows, got 2"),
        ]
        for second_cfg, cfg, error in cases:
            with self.subTest(label=second_cfg), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "driver.json"
                rows = [self.row, dict(self.row, cfg=second_cfg)]
                path.write_text(json.dumps(self.report(rows)), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, error):
                    bench.validate_report(path, "fashion", cfg)

    def test_validates_named_sweep_points_for_each_mode(self):
        cases = [
            (
                {
                    "af": {
                        "mode": "sq4u",
                        "rerank_n": 24,
                        "sweeps_quick": [16, (20, 0), (20, 28, 0.123456789)],
                    }
                },
                [
                    "sq4u_hs_pf2 ef=16 rn=24",
                    "sq4u_hs_pf2 ef=20",
                    "sq4u_hs_pf2 ef=20 rn=28 teps=0.123457",
                ],
                [
                    "sq4u_hs_pf2 ef=21 rn=28 teps=0.123457",
                    "sq4u_hs_pf2 ef=20 rn=29 teps=0.123457",
                    "sq4u_hs_pf2 ef=20 rn=28 teps=0.2",
                ],
                "sq4u_hs",
            ),
            (
                {"af": {"mode": "sq4u", "pf2hop": "0", "sweeps_quick": [16]}},
                ["sq4u_hs ef=16"],
                [],
                "sq4u_hs_pf2",
            ),
            (
                {"af": {"mode": "scantier_res", "sweeps_quick": [(52, 110), (56, 100)]}},
                ["scantier_res np=52 sr=110", "scantier_res np=56 sr=100"],
                ["scantier_res np=57 sr=100", "scantier_res np=56 sr=110"],
                "other_scantier_res",
            ),
            (
                {
                    "af": {
                        "mode": "fp16_hs",
                        "perdim_sq8": "1",
                        "rerank_n": 12,
                        "sweeps_quick": [16, 20],
                    }
                },
                ["pdsq8_hs ef=16 rn=12", "pdsq8_hs ef=20 rn=12"],
                ["pdsq8_hs ef=21 rn=12", "pdsq8_hs ef=20 rn=13", "pdsq8_hs ef=20"],
                "fp16_hs",
            ),
            (
                {"af": {"mode": "fp16_hs", "perdim_sq8": 1, "rerank_n": -1, "sweeps_quick": [16]}},
                ["pdsq8_hs ef=16"],
                ["pdsq8_hs ef=16 rn=12"],
                "fp16_hs",
            ),
            (self.cfg, ["fp16_hs ef=16"], [], "pdsq8_hs"),
            (
                {"is_set": True, "af": {"sweeps_quick": [18, 20]}},
                ["SetIndex ef=18", "SetIndex ef=20"],
                ["SetIndex ef=21"],
                "fp16_hs",
            ),
        ]
        for cfg, labels, substitutions, wrong_mode in cases:
            with self.subTest(cfg=cfg), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "driver.json"
                report = self.report([dict(self.row, cfg=label) for label in reversed(labels)])
                path.write_text(json.dumps(report), encoding="utf-8")
                self.assertEqual(bench.validate_report(path, "fashion", cfg), report)
                for substitute in substitutions:
                    with self.subTest(substitute=substitute):
                        rows = [dict(self.row, cfg=label) for label in [*labels[:-1], substitute]]
                        path.write_text(json.dumps(self.report(rows)), encoding="utf-8")
                        with self.assertRaisesRegex(RuntimeError, "ArcFlare quick sweep mismatch"):
                            bench.validate_report(path, "fashion", cfg)
                params = labels[-1].split(maxsplit=1)[1]
                for mode in (wrong_mode, ""):
                    with self.subTest(mode=mode):
                        rows = [
                            dict(self.row, cfg=label)
                            for label in [*labels[:-1], f"{mode} {params}"]
                        ]
                        path.write_text(json.dumps(self.report(rows)), encoding="utf-8")
                        with self.assertRaisesRegex(RuntimeError, "ArcFlare cfg mode mismatch"):
                            bench.validate_report(path, "fashion", cfg)

    def test_nonfinite_json_outside_metrics_prevents_publication(self):
        for token, key in [
            ("NaN", "metadata"),
            ("Infinity", "metadata"),
            ("-Infinity", "metadata"),
            ("1e999", "metadata"),
            ("-1e999", "isa"),
        ]:
            with self.subTest(token=token, key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                report = self.report([self.row])
                report[key] = {"nested": ["NUMBER"]}
                raw = json.dumps(report).replace('"NUMBER"', token)

                def driver(cmd, **kwargs):
                    Path(cmd[cmd.index("--out-json") + 1]).write_text(raw, encoding="utf-8")

                with (
                    patch.object(bench.subprocess, "run", side_effect=driver),
                    patch.object(Path, "rename") as rename,
                ):
                    with self.assertRaisesRegex(ValueError, "non-finite number"):
                        bench.run_driver(
                            root, "fashion", root, "avx2", "x86_64", "haswell", "YMM=7", self.cfg
                        )
                rename.assert_not_called()
                self.assertFalse((root / "results").exists())

    def test_scratch_cleanup_failure_prevents_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = None

            def driver(cmd, **kwargs):
                nonlocal work
                work = Path(cmd[cmd.index("--work-dir") + 1])
                Path(cmd[cmd.index("--out-json") + 1]).write_text(
                    json.dumps(self.report([self.row])), encoding="utf-8"
                )

            rmtree = shutil.rmtree

            def cleanup(path, *args, **kwargs):
                if Path(path) == work:
                    raise OSError("scratch cleanup failed")
                return rmtree(path, *args, **kwargs)

            with (
                patch.object(bench.subprocess, "run", side_effect=driver),
                patch.object(shutil, "rmtree", side_effect=cleanup),
                patch.object(Path, "rename") as rename,
            ):
                with self.assertRaisesRegex(OSError, "scratch cleanup failed"):
                    bench.run_driver(
                        root, "fashion", root, "avx2", "x86_64", "haswell", "YMM=7", self.cfg
                    )
            rename.assert_not_called()
            self.assertFalse((root / "results").exists())

    def test_publish_failure_leaves_no_partial_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.report([self.row])

            def driver(cmd, **kwargs):
                Path(cmd[cmd.index("--out-json") + 1]).write_text(
                    json.dumps(report), encoding="utf-8"
                )

            with (
                patch.object(bench.subprocess, "run", side_effect=driver),
                patch.object(Path, "rename", side_effect=OSError("publish failed")) as rename,
            ):
                with self.assertRaisesRegex(OSError, "publish failed"):
                    bench.run_driver(
                        root, "fashion", root, "avx2", "x86_64", "haswell", "YMM=7", self.cfg
                    )
            rename.assert_called_once()
            self.assertEqual(list(root.glob("results/*")), [])
            self.assertEqual(list(root.iterdir()), [root / "results"])

    def test_each_report_labels_native_target_not_host_capability(self):
        for isa, arch, label, evidence in [
            ("avx2", "x86_64", "AVX2", "YMM=7, ZMM=0"),
            ("avx512", "x86_64", "AVX-512", "YMM=7, ZMM=3"),
            ("neon", "aarch64", "NEON", "NEON arithmetic=3"),
            ("non-simd", "x86_64", "non-SIMD", "YMM=0, ZMM=0"),
        ]:
            with self.subTest(isa=isa), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                march, _ = bench.build_options(isa, arch)
                system = {"has_avx512": arch == "x86_64"}
                result = {
                    "dataset": "fashion",
                    "profile": "quick",
                    "system": system,
                    "engines": {"arcflare": {"rows": [self.row], "error": None}},
                }

                def driver(cmd, **kwargs):
                    Path(cmd[cmd.index("--out-json") + 1]).write_text(
                        json.dumps(result), encoding="utf-8"
                    )
                    Path(cmd[cmd.index("--out-md") + 1]).write_text(
                        "AVX-512 verified", encoding="utf-8"
                    )

                with patch.object(bench.subprocess, "run", side_effect=driver):
                    out_json, out_md = bench.run_driver(
                        root, "fashion", root, isa, arch, march, evidence, self.cfg
                    )
                report = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(
                    (report["isa"], report["arch"], report["target_march"]), (isa, arch, march)
                )
                self.assertEqual(report["system"], system)
                md = out_md.read_text(encoding="utf-8")
                self.assertIn(f"Native ISA: **{label}**", md)
                self.assertIn(evidence, md)
                self.assertIn("fp16_hs ef=16 | 0.9500 | 12.0 | 34.0", md)
                if isa != "avx512":
                    self.assertNotIn("AVX-512", md)


if __name__ == "__main__":
    unittest.main()
