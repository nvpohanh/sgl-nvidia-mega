#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Inventory the commits of an optimization stack for a per-optimization catalog.

For each commit: subject, author, date, the message body (design notes live there), files changed
with line counts, environment switches the diff adds (SGLANG_* / env names in added lines), and test
files touched. Output is Markdown (default) or JSON.

Examples:
  collect_stack.py --repo ~/mega --range f46f47d..10a574c --first-parent-skip-merges
  collect_stack.py --repo ~/mega --shas 26398f6 e8a4b3e 2922365 --json > inv.json
  collect_stack.py --repo ~/mega --range A..B --paths sgl_nvidia_mega/kimi_k31 docs
"""

import argparse
import json
import re
import subprocess
import sys

ENV_RE = re.compile(r"\b((?:SGLANG|SGL|VLLM|TRTLLM|FLASHINFER|NVIDIA)_[A-Z0-9_]{3,})\b")


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", repo, *args], check=True, capture_output=True, text=True
    ).stdout


def commits(repo, rng, shas, no_merges, paths):
    if shas:
        return [git(repo, "rev-parse", s).strip() for s in shas]
    cmd = ["rev-list", "--reverse"]
    if no_merges:
        cmd.append("--no-merges")
    cmd.append(rng)
    if paths:
        cmd += ["--", *paths]
    return git(repo, *cmd).split()


def describe(repo, sha, paths, body_lines):
    fmt = "%H%x00%an%x00%ad%x00%s%x00%b"
    h, author, date, subject, body = git(
        repo, "show", "-s", f"--format={fmt}", "--date=short", sha
    ).split("\0", 4)
    stat = git(
        repo, "show", "--numstat", "--format=", sha, *(["--", *paths] if paths else [])
    )
    files = []
    for line in stat.splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            files.append({"path": parts[2], "added": parts[0], "deleted": parts[1]})
    diff = git(
        repo,
        "show",
        "--format=",
        "--unified=0",
        sha,
        *(["--", *paths] if paths else []),
    )
    added = [
        l[1:]
        for l in diff.splitlines()
        if l.startswith("+") and not l.startswith("+++")
    ]
    envs = sorted({m.group(1) for l in added for m in ENV_RE.finditer(l)})
    body = body.strip().splitlines()
    return {
        "sha": h,
        "short": h[:10],
        "author": author,
        "date": date,
        "subject": subject,
        "body": body[:body_lines] if body_lines else body,
        "body_truncated": bool(body_lines) and len(body) > body_lines,
        "files": files,
        "tests": [
            f["path"]
            for f in files
            if "/test" in "/" + f["path"] or f["path"].startswith("test")
        ],
        "env_switches_added": envs,
    }


def to_markdown(items):
    out = ["# Stack inventory", ""]
    for it in items:
        out.append(f"## `{it['short']}` {it['subject']}")
        out.append(f"- {it['author']}, {it['date']}")
        if it["env_switches_added"]:
            out.append(
                f"- env names in added lines: {', '.join(it['env_switches_added'])}"
            )
        if it["tests"]:
            out.append(f"- tests: {', '.join(it['tests'])}")
        out.append(
            "- files: "
            + ", ".join(
                f"{f['path']} (+{f['added']}/-{f['deleted']})" for f in it["files"]
            )
        )
        if it["body"]:
            out.append("")
            out.append("```text")
            out.extend(it["body"])
            if it["body_truncated"]:
                out.append("[...]")
            out.append("```")
        out.append("")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--repo", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--range", help="git revision range, e.g. base..tip")
    g.add_argument("--shas", nargs="+", help="explicit commits, in reading order")
    p.add_argument(
        "--no-merges", action="store_true", help="skip merge commits in --range"
    )
    p.add_argument("--paths", nargs="*", default=[], help="limit to these paths")
    p.add_argument(
        "--body-lines", type=int, default=60, help="max message body lines (0 = all)"
    )
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    items = [
        describe(a.repo, s, a.paths, a.body_lines)
        for s in commits(a.repo, a.range, a.shas, a.no_merges, a.paths)
    ]
    if a.json:
        json.dump(items, sys.stdout, indent=1)
    else:
        print(to_markdown(items))


if __name__ == "__main__":
    main()
