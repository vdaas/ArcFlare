#!/usr/bin/env python3
"""End-to-end tests for the enhanced arcflare CLI (Unified + legacy + UX + negative cases)."""

import json
import os
import struct
import subprocess
import sys
import tempfile


def run(cli, args, stdin_data=None, check=True):
    res = subprocess.run(
        [cli, *args],
        input=stdin_data,
        text=True,
        capture_output=True,
    )
    if check and res.returncode != 0:
        raise AssertionError(
            f"command failed ({res.returncode}): {cli} {args}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    return res


def write_fvecs(path, rows):
    with open(path, "wb") as f:
        for row in rows:
            f.write(struct.pack("<i", len(row)))
            f.write(struct.pack(f"<{len(row)}f", *row))


def main():
    if len(sys.argv) < 2:
        print("usage: test_cli.py <path-to-arcflare-cli>", file=sys.stderr)
        return 2
    cli = sys.argv[1]

    # --help / --version / typo suggestion
    h = run(cli, ["--help"])
    assert "create" in h.stdout and "completions" in h.stdout
    v = run(cli, ["--version"])
    assert v.stdout.startswith("arcflare ")
    bad = run(cli, ["qury"], check=False)
    assert bad.returncode != 0
    assert "Did you mean 'query'?" in bad.stderr

    # Completions
    for sh in ("bash", "zsh", "fish"):
        c = run(cli, ["completions", sh])
        assert "arcflare" in c.stdout and "create" in c.stdout
    assert run(cli, ["completions", "tcsh"], check=False).returncode != 0

    with tempfile.TemporaryDirectory(prefix="af_cli_test_") as tmp:
        # Prepare 64 8-dim vectors in JSONL (with attrs), CSV, and fvecs
        dim = 8
        n = 64
        rows = [
            [float((i * 37 + j * 13 + i * j) % 197) / 100.0 for j in range(dim)] for i in range(n)
        ]
        jsonl_path = os.path.join(tmp, "data.jsonl")
        with open(jsonl_path, "w") as f:
            for i, r in enumerate(rows):
                obj = {
                    "vector": r,
                    "attrs": {"cat": "even" if i % 2 == 0 else "odd", "score": i * 10},
                }
                f.write(json.dumps(obj) + "\n")

        fvecs_path = os.path.join(tmp, "data.fvecs")
        write_fvecs(fvecs_path, rows)

        csv_path = os.path.join(tmp, "data.csv")
        with open(csv_path, "w") as f:
            f.write(",".join(f"d{j}" for j in range(dim)) + "\n")  # header row
            for r in rows:
                f.write(",".join(f"{x:.4f}" for x in r) + "\n")

        # 1. Unified create from JSONL with attrs + --json
        uidx = os.path.join(tmp, "u_idx")
        c_res = run(
            cli,
            ["create", uidx, "--input", jsonl_path, "--metric=l2", "--m=16", "--efc=80", "--json"],
        )
        c_json = json.loads(c_res.stdout)
        assert c_json["ok"] is True and c_json["size"] == n and c_json["dimension"] == dim

        # 2. info / load / config / verify (--json and text)
        v_res = run(cli, ["verify", uidx, "--json"])
        v_json = json.loads(v_res.stdout)
        assert v_json["ok"] is True and v_json["format"] == "unified" and v_json["size"] == n
        assert json.loads(run(cli, ["info", uidx, "--json"]).stdout)["size"] == n
        assert json.loads(run(cli, ["load", uidx, "--json"]).stdout)["ok"] is True
        assert json.loads(run(cli, ["config", uidx, "--json"]).stdout)["dimension"] == dim

        # 3. query with --vec, --json, and --filter expression
        q_str = ",".join(str(x) for x in rows[4])
        q_res = run(cli, ["query", uidx, "--vec", q_str, "-k", "5", "--ef=64", "--json"])
        q_json = json.loads(q_res.stdout)
        assert q_json["results"][0]["id"] == 4

        f_res = run(
            cli,
            [
                "query",
                uidx,
                "--vec",
                q_str,
                "-k",
                "10",
                "--ef=64",
                "--filter",
                "cat == 'odd' AND score BETWEEN 100 AND 300",
                "--json",
            ],
        )
        f_json = json.loads(f_res.stdout)
        assert len(f_json["results"]) > 0
        for hit in f_json["results"]:
            hid = hit["id"]
            assert hid % 2 == 1 and 10 <= hid <= 30

        # Invalid filter rejected
        assert (
            run(
                cli, ["query", uidx, "--vec", q_str, "--filter", "cat ===", "--json"], check=False
            ).returncode
            != 0
        )

        # 4. attr set & query
        run(cli, ["attr", uidx, "set", "4", "label", "special", "--json"])
        af_res = run(
            cli,
            ["query", uidx, "--vec", q_str, "-k", "3", "--filter", "label == 'special'", "--json"],
        )
        af_hits = json.loads(af_res.stdout)["results"]
        assert len(af_hits) == 1 and af_hits[0]["id"] == 4

        # 5. export csv & jsonl & fvecs
        exp_csv = os.path.join(tmp, "out.csv")
        run(cli, ["export", uidx, "--output", exp_csv, "--format=csv", "-q"])
        with open(exp_csv) as f:
            lines = [ln for ln in f if ln.strip()]
        assert len(lines) == n

        exp_fvecs = os.path.join(tmp, "out.fvecs")
        run(cli, ["export", uidx, "--output", exp_fvecs, "--format=fvecs", "-q"])
        assert os.path.getsize(exp_fvecs) == n * (4 + dim * 4)

        # 6. create from fvecs and stdin CSV
        fidx = os.path.join(tmp, "f_idx")
        run(
            cli,
            ["create", fidx, "--input", fvecs_path, "--metric=cosine", "--m=12", "--efc=64", "-q"],
        )
        assert json.loads(run(cli, ["verify", fidx, "--json"]).stdout)["size"] == n

        with open(csv_path) as f:
            csv_text = f.read()
        sidx = os.path.join(tmp, "s_idx")
        run(
            cli,
            ["create", sidx, "--input", "-", "--metric=l2", "--m=12", "--efc=64", "-q"],
            stdin_data=csv_text,
        )
        assert json.loads(run(cli, ["verify", sidx, "--json"]).stdout)["size"] == n

        # 7. rebalance
        rb = json.loads(run(cli, ["rebalance", uidx, "--m=12", "--efc=64", "--json"]).stdout)
        assert rb["ok"] is True and rb["size"] == n

        # 8. interactive shell via stdin pipe
        shell_in = f"info\nquery {q_str} 3 64\nquit\n"
        sh_res = run(cli, ["shell", uidx, "-q"], stdin_data=shell_in)
        assert "format=unified" in sh_res.stdout
        assert sh_res.stdout.splitlines()[1].startswith("4,")

        # 9. save (copy) and verify corruption detection
        copy_dir = os.path.join(tmp, "u_copy")
        run(cli, ["save", uidx, copy_dir, "-q"])
        assert json.loads(run(cli, ["verify", copy_dir, "--json"]).stdout)["ok"] is True
        meta_path = os.path.join(copy_dir, "arcflare_unified.meta")
        if os.path.exists(meta_path):
            with open(meta_path, "r+b") as f:
                data = bytearray(f.read())
                data[-1] ^= 0xFF
                f.seek(0)
                f.write(data)
            bad_v = run(cli, ["verify", copy_dir, "--json"], check=False)
            assert bad_v.returncode != 0

        # 10. legacy batch-insert + info + search with CSV & --vec + get-object
        lidx = os.path.join(tmp, "legacy_idx")
        run(cli, ["batch-insert", lidx, csv_path, "16", "l2", "1", "100", "-q"])
        assert json.loads(run(cli, ["info", lidx, "--json"]).stdout)["format"] == "legacy"
        ls_res = run(cli, ["search", lidx, csv_path, "2", "3", "32", "-q"])
        assert ls_res.stdout.strip().splitlines()[0].startswith("2,")
        ls_vec = run(cli, ["search", lidx, "--vec", q_str, "-k", "3", "--ef=32", "--json"])
        assert json.loads(ls_vec.stdout)["results"][0]["id"] == 4
        go = run(cli, ["get-object", lidx, "0", "-q"])
        assert len(go.stdout.strip().split(",")) == dim

        # 11. Negative cases & short flags / --input-format / --row=0
        assert run(cli, ["query", uidx, "--vec", q_str, "-k", "0"], check=False).returncode != 0
        assert (
            run(cli, ["verify", os.path.join(tmp, "does_not_exist")], check=False).returncode != 0
        )

        # create with --input-format=csv on extensionless file and -i short option
        noext_csv = os.path.join(tmp, "vectors_noext")
        with open(noext_csv, "w") as f:
            f.write(csv_text)
        fmt_idx = os.path.join(tmp, "fmt_idx")
        run(
            cli,
            ["create", fmt_idx, "-i", noext_csv, "--input-format=csv", "--m=12", "--efc=64", "-q"],
        )
        assert json.loads(run(cli, ["verify", fmt_idx, "--json"]).stdout)["size"] == n

        # export with -o short option
        exp_short = os.path.join(tmp, "out_short.csv")
        run(cli, ["export", uidx, "-o", exp_short, "--format=csv", "-q"])
        assert os.path.exists(exp_short) and os.path.getsize(exp_short) > 0

        # search <idx> <csv> --row=0
        sr0 = run(cli, ["search", lidx, csv_path, "--row=0", "-k", "3", "--ef=32", "--json"])
        assert json.loads(sr0.stdout)["results"][0]["id"] == 0

        # invalid --format rejected on query, export, search
        assert (
            run(cli, ["query", uidx, "--vec", q_str, "--format=xml"], check=False).returncode != 0
        )
        assert (
            run(
                cli, ["export", uidx, "--output", exp_short, "--format=xml"], check=False
            ).returncode
            != 0
        )
        assert (
            run(cli, ["search", lidx, "--vec", q_str, "--format=xml"], check=False).returncode != 0
        )

        # short vector rejected on Unified search / insert / update / shell
        short_vec = "1.0,2.0"
        assert run(cli, ["search", uidx, "--vec", short_vec], check=False).returncode != 0
        assert run(cli, ["insert", uidx, "--vec", short_vec], check=False).returncode != 0
        assert run(cli, ["update", uidx, "0", "--vec", short_vec], check=False).returncode != 0
        sh_bad = run(
            cli, ["shell", uidx, "-q"], stdin_data=f"query {short_vec}\ninsert {short_vec}\nquit\n"
        )
        assert "dimension" in sh_bad.stderr

        # trailing garbage rejected on JSON inline vector
        assert (
            run(cli, ["query", uidx, "--vec", "[1,2,3,4,5,6,7,8]junk"], check=False).returncode != 0
        )

        # missing option values rejected (no silent --filter bypass)
        assert run(cli, ["query", uidx, "--vec", q_str, "--filter"], check=False).returncode != 0
        assert (
            run(cli, ["create", os.path.join(tmp, "miss_idx"), "--input"], check=False).returncode
            != 0
        )
        assert run(cli, ["query", uidx, "--vec", q_str, "-k"], check=False).returncode != 0

        # unknown --input-format and attr --type rejected
        assert (
            run(
                cli,
                [
                    "create",
                    os.path.join(tmp, "badfmt_idx"),
                    "--input",
                    csv_path,
                    "--input-format=xml",
                ],
                check=False,
            ).returncode
            != 0
        )
        assert (
            run(
                cli, ["attr", uidx, "set", "0", "flag", "true", "--type=bool"], check=False
            ).returncode
            != 0
        )

        # default row=0 on search <idx> <csv>
        sr_def = run(cli, ["search", lidx, csv_path, "-k", "3", "--ef=32", "--json"])
        assert json.loads(sr_def.stdout)["results"][0]["id"] == 0

        # Unified get-object & export preserve external IDs (reordered L2) and rescale InnerProduct
        go_u = json.loads(run(cli, ["get-object", uidx, "4", "--json"]).stdout)
        assert go_u["id"] == 4 and len(go_u["vector"]) == dim
        for a, b in zip(go_u["vector"], rows[4]):
            assert abs(a - b) < 1e-2, f"L2 get-object mismatch: {a} vs {b}"

        exp_jsonl = os.path.join(tmp, "out_u.jsonl")
        run(cli, ["export", uidx, "-o", exp_jsonl, "--format=jsonl", "-q"])
        with open(exp_jsonl) as f:
            recs = [json.loads(ln) for ln in f if ln.strip()]
        assert len(recs) == n and recs[0]["id"] == 0 and recs[-1]["id"] == n - 1
        for a, b in zip(recs[4]["vector"], rows[4]):
            assert abs(a - b) < 1e-2, f"L2 export mismatch: {a} vs {b}"

        ip_idx = os.path.join(tmp, "ip_idx")
        run(cli, ["create", ip_idx, "-i", csv_path, "--metric=ip", "--m=12", "--efc=64", "-q"])
        go_ip = json.loads(run(cli, ["get-object", ip_idx, "4", "--json"]).stdout)
        assert len(go_ip["vector"]) == dim
        for a, b in zip(go_ip["vector"], rows[4]):
            assert abs(a - b) < 2e-2, f"IP get-object mismatch: {a} vs {b}"
        exp_ip = os.path.join(tmp, "out_ip.jsonl")
        run(cli, ["export", ip_idx, "-o", exp_ip, "--format=jsonl", "-q"])
        with open(exp_ip) as f:
            ip_recs = [json.loads(ln) for ln in f if ln.strip()]
        assert len(ip_recs) == n and len(ip_recs[4]["vector"]) == dim
        for a, b in zip(ip_recs[4]["vector"], rows[4]):
            assert abs(a - b) < 2e-2, f"IP export mismatch: {a} vs {b}"

        # symlink inside index dir and symlink index dir (with/without trailing slash) rejected by verify
        sym_dir = os.path.join(tmp, "sym_copy")
        run(cli, ["save", uidx, sym_dir, "-q"])
        os.symlink(csv_path, os.path.join(sym_dir, "evil_link"))
        assert run(cli, ["verify", sym_dir, "--json"], check=False).returncode != 0
        sym_idx = os.path.join(tmp, "sym_idx")
        os.symlink(uidx, sym_idx)
        assert run(cli, ["verify", sym_idx, "--json"], check=False).returncode != 0
        assert run(cli, ["verify", sym_idx + "/", "--json"], check=False).returncode != 0

    print("test_cli.py: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
