#!/usr/bin/env python3
"""Execute the fenced code blocks of the Markdown docs as tests (stdlib only).

Every fenced block must be accounted for, so documentation cannot rot silently:

  * ```text            inert output / diagram / layout; needs no marker.
  * any other language  must be preceded by one marker comment (blank lines
                        between the marker and the fence are allowed):
        <!-- doctest: run -->
        <!-- doctest: skip <reason> -->
  * an untagged fence, an unknown language, an unmarked block, a skip without
    a reason, or a dangling marker is an error.
  * File-level directives (anywhere outside a fence):
        <!-- doctest: skip-file <reason> -->            skip every unmarked block
        <!-- doctest: template <lang> <path> -->        wrap the file's `run`
                                                        blocks of <lang> in a template
    A template is a source file with a `{{BLOCKS}}` line; it supplies the
    includes / main() / fixture data that a documentation fragment omits.

Runnable blocks of one language in one file form a session: python blocks share
one namespace; cpp/c/go/rust/cmake blocks are concatenated, in document order,
into one program (cpp/c `#include` lines are hoisted). bash/sh/json blocks run
one by one. Failures are reported as `file:line` of the documentation block.
After the run a per-language run/skipped/failed table is printed, and the
number of skipped blocks per language may not exceed the committed baseline
(tests/doctest/skip_baseline.json), so skips cannot grow unnoticed.

Real build outputs are used: libarcflare.a (cpp, cmake), the C SDK library
(c, go, rust), and the nanobind module (python), built on demand below
--build-root. A language whose toolchain is missing is reported "unavailable"
and fails the run unless it is listed in --allow-missing.

Idea source: KCI-Vec tools/run_doc_code.py (design idea only, no code reused).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

ALIASES = {
    "bash": "bash",
    "shell": "bash",
    "zsh": "bash",
    "sh": "sh",
    "python": "python",
    "py": "python",
    "python3": "python",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cxx": "cpp",
    "go": "go",
    "golang": "go",
    "rust": "rust",
    "rs": "rust",
    "cmake": "cmake",
    "makefile": "makefile",
    "make": "makefile",
    "json": "json",
    "text": "text",
    "txt": "text",
}
LANG_ORDER = ["bash", "sh", "python", "cpp", "c", "go", "rust", "cmake", "makefile", "json", "text"]
SESSION_LANGS = {"python", "cpp", "c", "go", "rust", "cmake"}
TEMPLATE_LANGS = {"cpp", "c", "go", "rust", "cmake", "bash", "sh"}

FENCE_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
DIRECTIVE_RE = re.compile(r"^\s*<!--\s*doctest:\s*(?P<body>.*?)\s*-->\s*$")
BLOCK_MARK = "@@doctest-block "
MIN_REASON = 8


@dataclasses.dataclass
class Block:
    path: str
    line: int  # line of the opening fence (1-based)
    raw_lang: str
    lang: str  # normalized, "" when untagged
    code: list[str]
    marker: str | None = None  # "run" | "skip" | None
    reason: str = ""
    status: str = ""  # run | skipped | failed | unavailable | inert | deselected

    @property
    def code_line(self) -> int:
        return self.line + 1

    @property
    def where(self) -> str:
        return f"{self.path}:{self.line}"


@dataclasses.dataclass
class Doc:
    path: str
    blocks: list[Block] = dataclasses.field(default_factory=list)
    skip_file: str = ""
    templates: dict[str, str] = dataclasses.field(default_factory=dict)
    errors: list[str] = dataclasses.field(default_factory=list)


def parse_markdown(abs_path: Path, shown: str) -> Doc:
    doc = Doc(shown)
    lines = abs_path.read_text(encoding="utf-8").splitlines()
    i = 0
    pending: tuple[int, str] | None = None  # (line, body) of a run/skip marker awaiting its fence

    def flush_pending() -> None:
        nonlocal pending
        if pending is not None:
            doc.errors.append(
                f"{shown}:{pending[0]}: dangling marker (no fenced block follows): {pending[1]}"
            )
            pending = None

    while i < len(lines):
        line = lines[i]
        fm = FENCE_RE.match(line)
        if fm and not ("`" in fm.group("info") and fm.group("fence").startswith("`")):
            fence, indent = fm.group("fence"), fm.group("indent")
            info = fm.group("info").strip()
            raw_lang = info.split()[0].lower() if info else ""
            start = i + 1
            body: list[str] = []
            i += 1
            closed = False
            while i < len(lines):
                cm = re.match(r"^[ \t]*(`{3,}|~{3,})[ \t]*$", lines[i])
                if cm and cm.group(1)[0] == fence[0] and len(cm.group(1)) >= len(fence):
                    closed = True
                    break
                body.append(
                    lines[i][len(indent) :] if lines[i].startswith(indent) else lines[i].lstrip()
                )
                i += 1
            blk = Block(shown, start, raw_lang, ALIASES.get(raw_lang, ""), body)
            if not closed:
                doc.errors.append(f"{blk.where}: unclosed code fence")
            if pending is not None:
                kind, _, reason = pending[1].partition(" ")
                blk.marker, blk.reason = kind, reason.strip()
                pending = None
            doc.blocks.append(blk)
            i += 1
            continue
        dm = DIRECTIVE_RE.match(line)
        if dm:
            body_text = dm.group("body")
            kind, _, rest = body_text.partition(" ")
            rest = rest.strip()
            if kind in ("run", "skip"):
                flush_pending()
                pending = (i + 1, body_text)
            elif kind == "skip-file":
                if len(rest) < MIN_REASON:
                    doc.errors.append(
                        f"{shown}:{i + 1}: skip-file needs a reason (>= {MIN_REASON} chars)"
                    )
                doc.skip_file = rest
            elif kind == "template":
                parts = rest.split()
                if len(parts) != 2 or ALIASES.get(parts[0]) not in TEMPLATE_LANGS:
                    doc.errors.append(f"{shown}:{i + 1}: bad template directive: {body_text!r}")
                else:
                    doc.templates[ALIASES[parts[0]]] = parts[1]
            else:
                doc.errors.append(f"{shown}:{i + 1}: unknown doctest directive: {body_text!r}")
        elif line.strip():
            flush_pending()
        i += 1
    flush_pending()
    return doc


def validate(doc: Doc) -> None:
    for b in doc.blocks:
        if b.lang == "text":
            if b.marker:
                doc.errors.append(f"{b.where}: `text` blocks take no doctest marker")
            b.status = "inert"
            continue
        if not b.raw_lang:
            doc.errors.append(
                f"{b.where}: untagged fence; tag the language, or use ```text for output/diagrams"
            )
            continue
        if not b.lang:
            doc.errors.append(
                f"{b.where}: unsupported fence language {b.raw_lang!r}; use ```text or add a handler"
            )
            continue
        if b.marker is None and doc.skip_file:
            b.marker, b.reason = "skip", doc.skip_file
        if b.marker is None:
            doc.errors.append(
                f"{b.where}: [{b.lang}] block has no marker; add <!-- doctest: run --> or <!-- doctest: skip <reason> -->"
            )
        elif b.marker == "skip":
            if len(b.reason) < MIN_REASON:
                doc.errors.append(
                    f"{b.where}: [{b.lang}] skip needs a reason (>= {MIN_REASON} chars)"
                )
            else:
                b.status = "skipped"
        elif b.marker == "run" and b.reason:
            doc.errors.append(f"{b.where}: `run` takes no argument: {b.reason!r}")
    for lang in doc.templates:
        if not (REPO / doc.templates[lang]).is_file():
            doc.errors.append(f"{doc.path}: template for {lang} not found: {doc.templates[lang]}")


# ---------------------------------------------------------------------------
# Process helpers
# ---------------------------------------------------------------------------
class Ctx:
    def __init__(self, a: argparse.Namespace):
        self.repo = Path(a.repo).resolve()
        self.build_root = Path(a.build_root).resolve()
        py_path = Path(a.python)
        if os.sep in a.python or (os.altsep and os.altsep in a.python) or py_path.exists():
            # Preserve virtualenv symlinks (Path.resolve() dereferences to system python, dropping pyvenv.cfg).
            self.python = os.path.abspath(a.python)
        else:
            self.python = shutil.which(a.python) or a.python
        self.march = a.march
        self.timeout = a.timeout
        self.built: dict[str, str | None] = {}
        self.cxx = (
            shutil.which(os.environ.get("CXX", "")) or shutil.which("g++") or shutil.which("c++")
        )
        self.clang = shutil.which("clang")
        self.clangxx = shutil.which("clang++")
        self.jobs = str(os.cpu_count() or 2)


def run(cmd, cwd=None, env=None, timeout=None, stdin_text=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            env=e,
            capture_output=True,
            text=True,
            timeout=timeout,
            input=stdin_text,
            errors="replace",
        )
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as ex:
        out = ex.stdout or b""
        out = out.decode(errors="replace") if isinstance(out, bytes) else out
        return 124, out + f"\n[doctest] timed out after {timeout}s"
    except FileNotFoundError as ex:
        return 127, f"[doctest] command not found: {ex}"


def tail(text: str, n: int = 40) -> str:
    ls = text.rstrip().splitlines()
    return "\n".join(ls[-n:])


def have_py_modules(py: str, mods: list[str]) -> list[str]:
    missing = []
    for m in mods:
        rc, _ = run([py, "-c", f"import {m}"])
        if rc != 0:
            missing.append(f"python module {m}")
    return missing


def missing_tools(
    lang: str, ctx: Ctx, blocks: list[Block], has_template: bool = False
) -> list[str]:
    miss: list[str] = []

    def need(*tools: str) -> None:
        miss.extend(t for t in tools if not shutil.which(t))

    if lang in ("bash", "sh"):
        need(lang)
        if (
            has_template
        ):  # the README fixture builds the CLI (HDF5) and writes an ANN-Benchmarks file with h5py
            need("cmake")
            if not ctx.cxx:
                miss.append("c++ compiler")
            miss.extend(have_py_modules(ctx.python, ["numpy", "h5py"]))
    elif lang == "python":
        if not shutil.which(ctx.python) and not Path(ctx.python).exists():
            miss.append(f"python interpreter {ctx.python}")
        elif any("arcflare" in "\n".join(b.code) for b in blocks):
            need("cmake")
            if not ctx.cxx:
                miss.append("c++ compiler")
            miss.extend(have_py_modules(ctx.python, ["numpy", "nanobind"]))
    elif lang == "cpp":
        need("cmake")
        if not ctx.cxx:
            miss.append("c++ compiler")
    elif lang == "cmake":
        need("cmake")
        if not ctx.cxx:
            miss.append("c++ compiler")
    elif lang == "c":
        need("cmake")
        if not (ctx.clang and ctx.clangxx):
            miss.append("clang/clang++ (the C SDK is linked against libomp)")
    elif lang == "go":
        need("go", "cmake")
        if not (ctx.clang and ctx.clangxx):
            miss.append("clang/clang++ (the Go SDK links libomp)")
    elif lang == "rust":
        need("cargo", "rustc", "cmake")
        if not (ctx.clang and ctx.clangxx):
            miss.append("clang/clang++ (the Rust SDK links libomp)")
    return miss


def build_cmake(
    ctx: Ctx, key: str, src: Path, target: str, extra: list[str], env=None
) -> tuple[bool, str]:
    ck = f"{key}/{target}"
    if ck in ctx.built:
        return ctx.built[ck] is None, ctx.built[ck] or ""
    bdir = ctx.build_root / key
    bdir.mkdir(parents=True, exist_ok=True)
    base = ["cmake", "-S", str(src), "-B", str(bdir), "-DCMAKE_BUILD_TYPE=Release"] + extra
    rc, out = run(base, env=env, timeout=ctx.timeout)
    if rc == 0:
        rc, o2 = run(
            ["cmake", "--build", str(bdir), "--target", target, "--parallel", ctx.jobs],
            env=env,
            timeout=ctx.timeout * 4,
        )
        out += o2
    ctx.built[ck] = None if rc == 0 else f"build of {key} ({target}) failed:\n{tail(out)}"
    return rc == 0, ctx.built[ck] or ""


def build_core(ctx: Ctx, target: str = "arcflare"):
    # CLI stays ON so one configured tree serves both the library and `build/cmd/arcflare`;
    # only the requested target is built (the CLI needs HDF5, the library does not).
    ok, msg = build_cmake(
        ctx,
        "core",
        ctx.repo,
        target,
        ["-DARCFLARE_BUILD_TESTS=OFF", "-DARCFLARE_BUILD_CLI=ON", f"-DARCFLARE_MARCH={ctx.march}"],
        env={"CXX": ctx.cxx or ""},
    )
    return ok, msg, ctx.build_root / "core"


def build_csdk(ctx: Ctx):
    ok, msg = build_cmake(
        ctx,
        "csdk",
        ctx.repo / "sdks" / "c",
        "arcflare_c",
        ["-DARCFLARE_C_BUILD_TESTS=OFF"],
        env={"CC": ctx.clang or "", "CXX": ctx.clangxx or ""},
    )
    return ok, msg, ctx.build_root / "csdk"


def build_pyext(ctx: Ctx):
    ok, msg = build_cmake(
        ctx,
        "pyext",
        ctx.repo / "sdks" / "python",
        "arcflare_ext",
        [f"-DPython_EXECUTABLE={shutil.which(ctx.python) or ctx.python}"],
        env={"CXX": ctx.cxx or ""},
    )
    return ok, msg, ctx.build_root / "pyext"


# ---------------------------------------------------------------------------
# Handlers. Each returns (ok, message); message carries file:line of the block.
# ---------------------------------------------------------------------------
def run_shell(lang: str, b: Block, ctx: Ctx, template: tuple[Path, str] | None = None):
    """One block per fresh temp dir. An optional template is a shell preamble (fixtures) before {{BLOCKS}}.

    ARCFLARE_DOC_CORE (a configured+built tree whose CLI is build/cmd/arcflare), ARCFLARE_DOC_REPO and
    ARCFLARE_DOC_PYTHON are exported for templates; the CLI is built only when a template is used.
    """
    env = {
        "ARCFLARE_DOC_REPO": str(ctx.repo),
        "ARCFLARE_DOC_PYTHON": shutil.which(ctx.python) or ctx.python,
    }
    if template:
        ok, msg, core = build_core(ctx, "arcflare_cli")
        if not ok:
            return False, f"{b.where}: [{lang}] {msg}"
        env["ARCFLARE_DOC_CORE"] = str(core)
        script = assemble(template[0], template[1], [b], None, False).text
    else:
        script = "\n".join(b.code)
    cmd = (
        ["bash", "-euo", "pipefail", "-c", script]
        if lang == "bash"
        else ["sh", "-eu", "-c", script]
    )
    with tempfile.TemporaryDirectory(prefix="doctest-sh-") as wd:
        rc, out = run(cmd, cwd=wd, env=env, timeout=ctx.timeout)
    return rc == 0, f"{b.where}: [{lang}] exit {rc}\n{tail(out)}" if rc else ""


def run_json(b: Block, ctx: Ctx):
    try:
        json.loads("\n".join(b.code))
    except ValueError as ex:
        return False, f"{b.where}: [json] invalid JSON: {ex}"
    return True, ""


PY_DRIVER = r"""
import json, sys, traceback
blocks = json.load(open(sys.argv[1]))
ns = {"__name__": "__main__"}
for b in blocks:
    sys.stderr.write("@@MARK@@%s:%d\n" % (b["file"], b["line"]))
    sys.stderr.flush()
    src = "\n" * (b["line"]) + b["code"]   # code starts on line `line + 1`
    try:
        exec(compile(src, b["file"], "exec"), ns)
    except SystemExit as ex:
        if ex.code not in (None, 0):
            print("doctest: SystemExit(%r) in block %s:%d" % (ex.code, b["file"], b["line"]), file=sys.stderr)
            sys.exit(1)
    except BaseException:
        traceback.print_exc()
        print("doctest: block %s:%d failed" % (b["file"], b["line"]), file=sys.stderr)
        sys.exit(1)
"""


def run_python(blocks: list[Block], ctx: Ctx):
    env = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    if any("arcflare" in "\n".join(b.code) for b in blocks):
        ok, msg, d = build_pyext(ctx)
        if not ok:
            return False, f"{blocks[0].where}: [python] {msg}"
        env["PYTHONPATH"] = os.pathsep.join([str(d), str(ctx.repo / "sdks" / "python")])
    spec = [{"file": b.path, "line": b.line, "code": "\n".join(b.code)} for b in blocks]
    with tempfile.TemporaryDirectory(prefix="doctest-py-") as wd:
        Path(wd, "blocks.json").write_text(json.dumps(spec))
        Path(wd, "driver.py").write_text(PY_DRIVER.replace("@@MARK@@", BLOCK_MARK))
        rc, out = run(
            [ctx.python, "driver.py", "blocks.json"], cwd=wd, env=env, timeout=ctx.timeout
        )
    if rc == 0:
        return True, ""
    return False, f"{blocks[0].path}: [python] exit {rc}\n{tail(strip_marks(out))}"


def strip_marks(out: str) -> str:
    return "\n".join(l for l in out.splitlines() if not l.startswith(BLOCK_MARK))


@dataclasses.dataclass
class Assembled:
    text: str
    origin: dict[int, str]  # generated line number -> "file:line"


def assemble(
    template_path: Path,
    template_shown: str,
    blocks: list[Block],
    marker_fmt: str | None,
    hoist_includes: bool,
) -> Assembled:
    pre, post = [], []
    cur = pre
    for n, l in enumerate(template_path.read_text(encoding="utf-8").splitlines(), 1):
        if l.strip() == "{{BLOCKS}}":
            cur = post
            continue
        cur.append((l, f"{template_shown}:{n}"))
    if cur is pre:
        raise ValueError(f"{template_shown}: template has no {{{{BLOCKS}}}} line")
    hoisted: list[tuple[str, str]] = []
    body: list[tuple[str, str]] = []
    for b in blocks:
        if marker_fmt:
            body.append((marker_fmt % f"{b.path}:{b.line}", f"{b.path}:{b.line}"))
        for k, l in enumerate(b.code):
            origin = f"{b.path}:{b.code_line + k}"
            if hoist_includes and l.lstrip().startswith("#include"):
                hoisted.append((l, origin))
            else:
                body.append((l, origin))
    allines = hoisted + pre + body + post
    return Assembled(
        "\n".join(t for t, _ in allines) + "\n", {n: o for n, (_, o) in enumerate(allines, 1)}
    )


def rewrite(out: str, asm: Assembled, gen_name: str) -> str:
    pat = re.compile(r"(?:\./|src/)?" + re.escape(gen_name) + r":(\d+)")
    return pat.sub(lambda m: asm.origin.get(int(m.group(1)), m.group(0)), out)


def locate(out: str, blocks: list[Block]) -> str:
    """Return the doc block a failure belongs to: first rewritten doc path:line, else last runtime marker."""
    paths = {b.path for b in blocks}
    for m in re.finditer(r"([^\s:()\[\]]+):(\d+)", out):
        if m.group(1) in paths:
            return f"{m.group(1)}:{m.group(2)}"
    marks = [l[len(BLOCK_MARK) :].strip() for l in out.splitlines() if l.startswith(BLOCK_MARK)]
    return f"last started block {marks[-1]}" if marks else "unknown block"


def finish(lang: str, blocks: list[Block], rc: int, out: str, asm: Assembled, gen: str, phase: str):
    if rc == 0:
        return True, ""
    shown = strip_marks(rewrite(out, asm, gen))
    return (
        False,
        f"{blocks[0].path}: [{lang}] {phase} failed (exit {rc}); failing at {locate(rewrite(out, asm, gen), blocks)}\n{tail(shown)}",
    )


def run_cpp(blocks: list[Block], tmpl: Path, tshown: str, ctx: Ctx):
    ok, msg, core = build_core(ctx)
    lib = core / "libarcflare.a"
    if not ok:
        return False, f"{blocks[0].where}: [cpp] {msg}"
    asm = assemble(tmpl, tshown, blocks, '  std::fputs("' + BLOCK_MARK + '%s\\n", stderr);', True)
    with tempfile.TemporaryDirectory(prefix="doctest-cpp-") as wd:
        Path(wd, "doc_main.cpp").write_text(asm.text)
        cc = [
            ctx.cxx,
            "-std=c++20",
            "-O1",
            f"-march={ctx.march}",
            "-fopenmp",
            "-I",
            str(ctx.repo / "include"),
            "doc_main.cpp",
            str(lib),
            "-o",
            "doc_main",
        ]
        rc, out = run(cc, cwd=wd, timeout=ctx.timeout)
        if rc:
            return finish("cpp", blocks, rc, out, asm, "doc_main.cpp", "compile")
        rc, out = run(["./doc_main"], cwd=wd, timeout=ctx.timeout)
        return finish("cpp", blocks, rc, out, asm, "doc_main.cpp", "run")


def run_c(blocks: list[Block], tmpl: Path, tshown: str, ctx: Ctx):
    ok, msg, d = build_csdk(ctx)
    if not ok:
        return False, f"{blocks[0].where}: [c] {msg}"
    asm = assemble(tmpl, tshown, blocks, '  fputs("' + BLOCK_MARK + '%s\\n", stderr);', True)
    with tempfile.TemporaryDirectory(prefix="doctest-c-") as wd:
        Path(wd, "doc_main.c").write_text(asm.text)
        cc = [
            ctx.clang,
            "-std=c11",
            "-O1",
            "-fopenmp",
            "-I",
            str(ctx.repo / "sdks" / "c" / "include"),
            "doc_main.c",
            str(d / "libarcflare_c.a"),
            "-lstdc++",
            "-lm",
            "-o",
            "doc_main",
        ]
        rc, out = run(cc, cwd=wd, timeout=ctx.timeout)
        if rc:
            return finish("c", blocks, rc, out, asm, "doc_main.c", "compile")
        rc, out = run(["./doc_main"], cwd=wd, timeout=ctx.timeout)
        return finish("c", blocks, rc, out, asm, "doc_main.c", "run")


def run_go(blocks: list[Block], tmpl: Path, tshown: str, ctx: Ctx):
    ok, msg, d = build_csdk(ctx)
    if not ok:
        return False, f"{blocks[0].where}: [go] {msg}"
    asm = assemble(tmpl, tshown, blocks, '  println("' + BLOCK_MARK + '%s")', False)
    with tempfile.TemporaryDirectory(prefix="doctest-go-") as wd:
        Path(wd, "main.go").write_text(asm.text)
        Path(wd, "go.mod").write_text(
            textwrap.dedent(f"""\
            module docrun

            go 1.21

            require github.com/vdaas/arcflare-go v0.0.0

            replace github.com/vdaas/arcflare-go => {ctx.repo / "sdks" / "go" / "arcflare"}
            """)
        )
        env = {
            "CGO_ENABLED": "1",
            "CC": ctx.clang or "",
            "CXX": ctx.clangxx or "",
            "GOFLAGS": "-mod=mod",
            "GOTOOLCHAIN": "local",
            "CGO_LDFLAGS": f"-L{d} -larcflare_c -lstdc++ -lm -lomp",
        }
        rc, out = run(
            ["go", "build", "-o", "doc_main", "."], cwd=wd, env=env, timeout=ctx.timeout * 2
        )
        if rc:
            return finish("go", blocks, rc, out, asm, "main.go", "compile")
        rc, out = run(["./doc_main"], cwd=wd, env=env, timeout=ctx.timeout)
        return finish("go", blocks, rc, out, asm, "main.go", "run")


def run_rust(blocks: list[Block], tmpl: Path, tshown: str, ctx: Ctx):
    asm = assemble(tmpl, tshown, blocks, '  eprintln!("' + BLOCK_MARK + '{}", "%s");', False)
    with tempfile.TemporaryDirectory(prefix="doctest-rs-") as wd:
        Path(wd, "src").mkdir()
        Path(wd, "src", "main.rs").write_text(asm.text)
        Path(wd, "Cargo.toml").write_text(
            textwrap.dedent(f"""\
            [package]
            name = "docrun"
            version = "0.0.0"
            edition = "2021"

            [dependencies]
            arcflare = {{ path = "{ctx.repo / "sdks" / "rust" / "arcflare"}" }}

            [workspace]
            """)
        )
        lock = ctx.repo / "sdks" / "rust" / "Cargo.lock"
        if lock.is_file():
            shutil.copy(lock, Path(wd, "Cargo.lock"))
        env = {
            "CARGO_TARGET_DIR": str(ctx.build_root / "rust-target"),
            "CC": ctx.clang or "",
            "CXX": ctx.clangxx or "",
        }
        rc, out = run(["cargo", "build", "--quiet"], cwd=wd, env=env, timeout=ctx.timeout * 4)
        if rc:
            return finish("rust", blocks, rc, out, asm, "main.rs", "compile")
        rc, out = run(
            [str(ctx.build_root / "rust-target" / "debug" / "docrun")],
            cwd=wd,
            env=env,
            timeout=ctx.timeout,
        )
        return finish("rust", blocks, rc, out, asm, "main.rs", "run")


def run_cmake(blocks: list[Block], tmpl: Path, tshown: str, ctx: Ctx):
    asm = assemble(tmpl, tshown, blocks, None, False)
    with tempfile.TemporaryDirectory(prefix="doctest-cmake-") as wd:
        Path(wd, "CMakeLists.txt").write_text(asm.text)
        env = {"CXX": ctx.cxx or ""}
        rc, out = run(
            [
                "cmake",
                "-S",
                ".",
                "-B",
                "build",
                f"-DARCFLARE_DOC_REPO={ctx.repo}",
                f"-DARCFLARE_MARCH={ctx.march}",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            cwd=wd,
            env=env,
            timeout=ctx.timeout,
        )
        if rc:
            return finish("cmake", blocks, rc, out, asm, "CMakeLists.txt", "configure")
        rc, out = run(
            ["cmake", "--build", "build", "--parallel", ctx.jobs],
            cwd=wd,
            env=env,
            timeout=ctx.timeout * 4,
        )
        return finish("cmake", blocks, rc, out, asm, "CMakeLists.txt", "build")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def default_paths() -> list[Path]:
    found: set[Path] = set()
    for pat in ("*.md", "docs/**/*.md", "sdks/**/*.md"):
        for p in glob.glob(str(REPO / pat), recursive=True):
            rel = Path(p).relative_to(REPO).parts
            if any(
                part.startswith(("build", "_build", "_cbuild", "target", "."))
                or part == "node_modules"
                for part in rel[:-1]
            ):
                continue
            found.add(Path(p))
    return sorted(found)


def shown_path(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="*", help="Markdown files (default: README.md, docs/, sdks/)")
    ap.add_argument(
        "--repo", default=str(REPO), help="repository root used for builds (default: this checkout)"
    )
    ap.add_argument("--build-root", default=str(REPO / "build-doctest"))
    ap.add_argument(
        "--python",
        default=sys.executable,
        help="interpreter for python blocks (needs numpy + nanobind for arcflare_ext)",
    )
    ap.add_argument(
        "--march",
        default="x86-64-v3",
        help="-march for the cpp/cmake core build (default: x86-64-v3, AVX2)",
    )
    ap.add_argument(
        "--timeout", type=int, default=900, help="seconds per command (builds get a multiple)"
    )
    ap.add_argument(
        "--only",
        default="",
        help="comma-separated languages to run (others are reported as deselected)",
    )
    ap.add_argument(
        "--allow-missing",
        default="",
        help="comma-separated languages whose missing toolchain is reported but not fatal",
    )
    ap.add_argument(
        "--baseline",
        default="",
        help="max skipped blocks per language (JSON); 'none' disables the ratchet. "
        "Default: tests/doctest/skip_baseline.json for a default (whole-repo) run, none when paths are given",
    )
    ap.add_argument(
        "--list", action="store_true", help="list blocks and their markers, do not execute"
    )
    args = ap.parse_args(argv)

    ctx = Ctx(args)
    only = {ALIASES.get(x, x) for x in args.only.split(",") if x}
    allow = {ALIASES.get(x, x) for x in args.allow_missing.split(",") if x}
    paths = [Path(p) for p in args.paths] if args.paths else default_paths()

    docs: list[Doc] = []
    errors: list[str] = []
    for p in paths:
        if not p.is_file():
            errors.append(f"{p}: not a file")
            continue
        d = parse_markdown(p, shown_path(p))
        validate(d)
        docs.append(d)
        errors.extend(d.errors)

    blocks = [b for d in docs for b in d.blocks]
    if args.list:
        for b in blocks:
            print(
                f"{b.where}\t{b.lang or b.raw_lang or '-'}\t{b.marker or ('inert' if b.lang == 'text' else 'UNMARKED')}\t{b.reason}"
            )

    failures: list[str] = []
    unavailable_msgs: list[str] = []
    if not args.list and not errors:
        for d in docs:
            by_lang: dict[str, list[Block]] = {}
            for b in d.blocks:
                if b.marker == "run":
                    if only and b.lang not in only:
                        b.status = "deselected"
                    else:
                        by_lang.setdefault(b.lang, []).append(b)
            for lang, bl in by_lang.items():
                groups = [[b] for b in bl] if lang not in SESSION_LANGS else [bl]
                miss = missing_tools(lang, ctx, bl, lang in d.templates)
                if miss:
                    for b in bl:
                        b.status = "unavailable"
                    unavailable_msgs.append(
                        f"{d.path}: [{lang}] {len(bl)} block(s) not run, missing: {', '.join(miss)}"
                    )
                    continue
                for g in groups:
                    try:
                        ok, msg = dispatch(lang, g, d, ctx)
                    except Exception as ex:  # a handler bug must not look like a pass
                        ok, msg = False, f"{g[0].where}: [{lang}] runner error: {ex!r}"
                    for b in g:
                        b.status = "run" if ok else "failed"
                    if not ok:
                        failures.append(msg)
                    else:
                        print(
                            f"ok   {d.path} [{lang}] {len(g)} block(s): "
                            + ", ".join(str(b.line) for b in g)
                        )
        for b in blocks:
            if b.marker == "skip" and only and b.lang not in only:
                b.status = "deselected"

    # ---- report -----------------------------------------------------------
    counts: dict[str, dict[str, int]] = {}
    for b in blocks:
        if b.lang:
            counts.setdefault(b.lang, {}).setdefault(b.status or "unchecked", 0)
            counts[b.lang][b.status or "unchecked"] += 1
    if not args.list:
        print()
        for b in blocks:
            if b.status == "skipped":
                print(f"skip {b.where} [{b.lang}] {b.reason}")
        cols = ["run", "skipped", "failed", "unavailable", "deselected", "inert"]
        print("\n%-9s" % "language" + "".join(f"{c:>12}" for c in cols) + f"{'total':>8}")
        tot = {c: 0 for c in cols}
        for lang in LANG_ORDER:
            if lang in counts:
                row = counts[lang]
                print(
                    "%-9s" % lang
                    + "".join(f"{row.get(c, 0):>12}" for c in cols)
                    + f"{sum(row.values()):>8}"
                )
                for c in cols:
                    tot[c] += row.get(c, 0)
        print("%-9s" % "TOTAL" + "".join(f"{tot[c]:>12}" for c in cols) + f"{sum(tot.values()):>8}")

    # ---- skip ratchet -----------------------------------------------------
    ratchet: list[str] = []
    baseline = args.baseline or (
        "none" if args.paths else str(REPO / "tests" / "doctest" / "skip_baseline.json")
    )
    if baseline != "none" and not args.list:
        bp = Path(baseline)
        if bp.is_file():
            base = json.loads(bp.read_text())
            for lang, row in counts.items():
                n, allowed = row.get("skipped", 0), base.get(lang, 0)
                if n > allowed:
                    ratchet.append(
                        f"skipped [{lang}] blocks grew: {n} > baseline {allowed} ({bp}); justify each new skip, then raise the baseline in the same PR"
                    )
                elif n < allowed:
                    print(
                        f"note: skipped [{lang}] = {n} < baseline {allowed}; lower {bp.name} to lock in the gain"
                    )
        else:
            ratchet.append(f"skip baseline missing: {bp}")

    fatal_unavailable = [
        m for m in unavailable_msgs if re.search(r"\[(\w+)\]", m).group(1) not in allow
    ]
    for m in unavailable_msgs:
        print(
            ("UNAVAILABLE (allowed) " if m not in fatal_unavailable else "UNAVAILABLE ") + m,
            file=sys.stderr,
        )
    for e in errors:
        print("ERROR " + e, file=sys.stderr)
    for f in failures:
        print("FAIL " + f, file=sys.stderr)
    for r in ratchet:
        print("ERROR " + r, file=sys.stderr)
    bad = bool(errors or failures or ratchet or fatal_unavailable)
    if not args.list:
        print("\nRESULT: " + ("FAILED" if bad else "OK"))
    return 1 if bad else 0


def dispatch(lang: str, g: list[Block], d: Doc, ctx: Ctx):
    if lang in ("bash", "sh"):
        t = d.templates.get(lang)
        return run_shell(lang, g[0], ctx, (ctx.repo / t, t) if t else None)
    if lang == "json":
        return run_json(g[0], ctx)
    if lang == "python":
        return run_python(g, ctx)
    if lang in TEMPLATE_LANGS:
        t = d.templates.get(lang)
        if not t:
            return (
                False,
                f"{g[0].where}: [{lang}] no `<!-- doctest: template {lang} PATH -->` directive in {d.path}",
            )
        fn = {"cpp": run_cpp, "c": run_c, "go": run_go, "rust": run_rust, "cmake": run_cmake}[lang]
        return fn(g, ctx.repo / t, t, ctx)
    return False, f"{g[0].where}: no runner for language {lang}; mark the block skip"


if __name__ == "__main__":
    sys.exit(main())
