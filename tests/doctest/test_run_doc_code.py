#!/usr/bin/env python3
"""Self-test of scripts/run_doc_code.py (stdlib only; needs bash and python3, no build toolchain).

Includes the negative tests: a deliberately broken block must make the runner fail and name
the documentation file:line, and every unaccounted-for block shape must be rejected.
Run: python3 tests/doctest/test_run_doc_code.py
"""

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "scripts" / "run_doc_code.py"


def run_runner(md: str, *extra: str, name: str = "doc.md"):
    with tempfile.TemporaryDirectory(prefix="doctest-selftest-") as d:
        p = Path(d, name)
        p.write_text(textwrap.dedent(md).lstrip("\n"))
        proc = subprocess.run(
            [sys.executable, str(RUNNER), str(p), *extra],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return proc.returncode, proc.stdout, proc.stderr, p


class RunnerSelfTest(unittest.TestCase):
    def test_good_blocks_pass_and_are_counted(self):
        rc, out, err, _ = run_runner("""
            <!-- doctest: run -->
            ```python
            x = 41
            ```

            <!-- doctest: run -->
            ```python
            assert x + 1 == 42   # shares the namespace of the previous block
            ```

            <!-- doctest: run -->
            ```bash
            test "$(echo hi)" = hi
            ```

            <!-- doctest: skip needs a GPU that CI runners do not have -->
            ```bash
            nvidia-smi
            ```

            ```text
            output only
            ```
            """)
        self.assertEqual(rc, 0, err)
        rows = {
            l.split()[0]: l.split()
            for l in out.splitlines()
            if l.split()[:1] in (["python"], ["bash"])
        }
        self.assertEqual(rows["python"][1:4], ["2", "0", "0"])  # run skipped failed
        self.assertEqual(rows["bash"][1:4], ["1", "1", "0"])
        self.assertIn("skip ", out)
        self.assertIn("RESULT: OK", out)

    def test_broken_python_block_fails_with_doc_line(self):
        rc, out, err, p = run_runner("""
            intro line

            <!-- doctest: run -->
            ```python
            a = 1
            raise RuntimeError("boom")
            ```
            """)
        self.assertEqual(rc, 1)
        self.assertIn("RESULT: FAILED", out)
        # The raise statement is on line 6 of the document.
        self.assertIn(f'File "{p}", line 6', err)
        self.assertRegex(out, r"python\s+0\s+0\s+1")

    def test_syntax_error_in_python_block_fails(self):
        rc, _, err, p = run_runner("""
            <!-- doctest: run -->
            ```python
            def broken(:
            ```
            """)
        self.assertEqual(rc, 1)
        self.assertIn(f'File "{p}", line 3', err)

    def test_failing_bash_block_fails_with_doc_location(self):
        rc, out, err, p = run_runner("""
            <!-- doctest: run -->
            ```bash
            echo before
            exit 3
            ```
            """)
        self.assertEqual(rc, 1)
        self.assertIn(f"{p}:2: [bash] exit 3", err)

    def test_unmarked_block_is_rejected(self):
        rc, _, err, p = run_runner("""
            ```python
            print("no marker")
            ```
            """)
        self.assertEqual(rc, 1)
        self.assertIn(f"{p}:1: [python] block has no marker", err)

    def test_skip_without_reason_is_rejected(self):
        rc, _, err, _ = run_runner("""
            <!-- doctest: skip -->
            ```python
            print("x")
            ```
            """)
        self.assertEqual(rc, 1)
        self.assertIn("skip needs a reason", err)

    def test_untagged_fence_and_unknown_language_are_rejected(self):
        rc, _, err, _ = run_runner("""
            ```
            plain
            ```

            ```yaml
            a: 1
            ```
            """)
        self.assertEqual(rc, 1)
        self.assertIn("untagged fence", err)
        self.assertIn("unsupported fence language 'yaml'", err)

    def test_dangling_marker_and_marker_on_text_are_rejected(self):
        rc, _, err, _ = run_runner("""
            <!-- doctest: run -->

            prose that is not a fence

            <!-- doctest: skip because it is only a diagram, really -->
            ```text
            +--+
            ```
            """)
        self.assertEqual(rc, 1)
        self.assertIn("dangling marker", err)
        self.assertIn("`text` blocks take no doctest marker", err)

    def test_skip_file_marks_unmarked_blocks_as_skipped(self):
        rc, out, err, _ = run_runner("""
            <!-- doctest: skip-file historical snapshot, not meant to run -->
            ```python
            raise SystemExit(9)
            ```
            """)
        self.assertEqual(rc, 0, err)
        self.assertRegex(out, r"python\s+0\s+1\s+0")
        self.assertIn("historical snapshot", out)

    def test_skip_ratchet_fails_when_skips_grow(self):
        with tempfile.TemporaryDirectory(prefix="doctest-baseline-") as d:
            base = Path(d, "baseline.json")
            base.write_text(json.dumps({"python": 1}))
            md = """
                <!-- doctest: skip reason number one is long enough -->
                ```python
                pass
                ```

                <!-- doctest: skip reason number two is long enough -->
                ```python
                pass
                ```
                """
            rc, _, err, _ = run_runner(md, "--baseline", str(base))
            self.assertEqual(rc, 1)
            self.assertIn("skipped [python] blocks grew: 2 > baseline 1", err)
            base.write_text(json.dumps({"python": 2}))
            rc, out, err, _ = run_runner(md, "--baseline", str(base))
            self.assertEqual(rc, 0, err)

    def test_missing_toolchain_fails_unless_allowed(self):
        md = """
            <!-- doctest: run -->
            ```python
            print("x")
            ```
            """
        rc, _, err, _ = run_runner(md, "--python", "/nonexistent/python")
        self.assertEqual(rc, 1)
        self.assertIn("UNAVAILABLE", err)
        rc, out, err, _ = run_runner(
            md, "--python", "/nonexistent/python", "--allow-missing", "python"
        )
        self.assertEqual(rc, 0, err)
        self.assertRegex(out, r"python\s+0\s+0\s+0\s+1")  # run skipped failed unavailable

    def test_python_symlink_path_is_preserved(self):
        with tempfile.TemporaryDirectory(prefix="doctest-venv-") as d:
            link = Path(d) / "python-link"
            link.symlink_to(sys.executable)
            md = f"""
                <!-- doctest: run -->
                ```python
                import sys
                assert sys.executable == {str(link)!r}, sys.executable
                ```
                """
            rc, out, err, _ = run_runner(md, "--python", str(link))
            self.assertEqual(rc, 0, err)
            self.assertIn("RESULT: OK", out)

    def test_repository_docs_are_fully_accounted_for(self):
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--list"],
            capture_output=True,
            text=True,
            cwd=REPO,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("UNMARKED", proc.stdout)


if __name__ == "__main__":
    unittest.main()
