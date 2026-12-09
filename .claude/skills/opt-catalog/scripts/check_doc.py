#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Check a per-optimization catalog doc before it is committed.

The doc has one top-level section per PR ("## #<N>: <title>"); entries are "#### <ID>. <title>".

Checks:
- every entry has the metadata table rows and all answer sections;
- every entry sits in a PR's section, and its summary row names that PR;
- the summary table lists exactly the entry IDs, and vice versa;
- every "Changed by" row names an existing entry;
- every backticked repo path exists in the given git tree; with --pr, only that PR's section is checked
  (earlier sections describe the code as their PR merged it, and their paths may have moved since);
- no local paths, internal task-id hashes, or @mentions leak into the doc;
- warns about very short or very long entries, switch names not found in the tree (--env-prefix),
  campaign labels outside table rows (--label-re), and "us" / "+-" spellings.

Exit status 1 when an error is found. Warnings do not fail.

Example:
  check_doc.py docs/models/kimi_k31_optimizations.md --repo . --rev HEAD --pr 141 \
      --env-prefix SGLANG_NVIDIA_MEGAKERNEL_ --label-re '\bv[0-9.]+mk|\btier A\b|\bR[0-9]+-[A-Z]\b'
"""

import argparse
import re
import subprocess
import sys

TABLE_ROWS = [
    "Phase",
    "Code",
    "Default",
    "Numerics",
    "Served shapes",
    "Depends on",
    "Trace",
]
SECTIONS = [
    "**What it does.**",
    "**Why it helps.**",
    "**Constraints and drawbacks.**",
    "**Applicability.**",
    "**Measured gain.**",
    "**Alternatives.**",
    "**Is this the best approach?**",
]
# Topics the Applicability block must cover; labels may be combined ("Problem sizes and concurrency:").
APPLICABILITY = {
    "problem sizes": ["problem size"],
    "parallel configs": ["parallel config"],
    "concurrency": ["concurrency"],
    "other models": ["other model"],
    "how to generalize": ["to generalize"],
}
ENTRY_RE = re.compile(r"^#{3,4} ([A-Z]+-?\d+)\. (.+)$", re.M)
PR_RE = re.compile(r"^## #(\d+): ", re.M)
# Summary rows start with "| ID |" or "| [ID](#anchor) |", then the PR: "| #N |" or "| [#N](#anchor) |".
SUMMARY_RE = re.compile(
    r"^\| \[?([A-Z]+-?\d+)(?:\]\(#[^)]*\))? \|(?: \[?#(\d+)(?:\]\(#[^)]*\))? \|)?", re.M
)
PATH_RE = re.compile(
    r"`((?:sgl_nvidia_mega|benchmark|python|test|docs|csrc|include|src)/[A-Za-z0-9_./*-]+)`"
)
LEAKS = [
    (re.compile(r"/home/|/scratch|/tmp/"), "local path"),
    (re.compile(r"(?<![\w/@-])@[A-Za-z][\w-]+"), "@mention"),
    (re.compile(r"\b[0-9a-f]{8}:"), "looks like an internal task-id prefix"),
]


def tree_paths(repo, rev):
    if not repo:
        return None
    out = subprocess.run(
        ["git", "-C", repo, "ls-tree", "-r", "--name-only", rev],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return set(out.splitlines())


def path_exists(path, paths):
    if "*" in path:
        prefix = path.split("*")[0]
        return any(p.startswith(prefix) for p in paths)
    path = path.rstrip("/")
    return path in paths or any(p.startswith(path + "/") for p in paths)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("doc")
    p.add_argument("--repo", help="git repo holding the code the doc describes")
    p.add_argument("--rev", default="HEAD", help="revision of that code (default HEAD)")
    p.add_argument("--min-words", type=int, default=120)
    p.add_argument("--max-words", type=int, default=900)
    p.add_argument(
        "--env-prefix",
        action="append",
        default=[],
        help="switch prefix whose names must appear in the tree, e.g. SGLANG_NVIDIA_MEGAKERNEL_",
    )
    p.add_argument(
        "--label-re",
        help=r"regex of campaign labels allowed only in table rows, e.g. '\bv[0-9.]+mk'",
    )
    p.add_argument(
        "--pr",
        type=int,
        help="check code paths and switch names only in this PR's section",
    )
    a = p.parse_args()
    text = open(a.doc).read()
    errors, warnings = [], []

    entries = list(ENTRY_RE.finditer(text))
    if not entries:
        errors.append("no entries found (expected headings like '#### KDA1. Title')")
    ids = [m.group(1) for m in entries]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        errors.append(f"duplicate entry IDs: {sorted(dup)}")

    for i, m in enumerate(entries):
        end = entries[i + 1].start() if i + 1 < len(entries) else len(text)
        nxt = re.search(r"^#{1,4} ", text[m.end() : end], re.M)
        body = text[m.start() : m.end() + nxt.start()] if nxt else text[m.start() : end]
        for row in TABLE_ROWS:
            if f"| {row} |" not in body:
                errors.append(f"{m.group(1)}: missing table row '{row}'")
        for s in SECTIONS:
            if s not in body:
                errors.append(f"{m.group(1)}: missing section {s}")
        app = re.search(r"\*\*Applicability\.\*\*(.*?)\*\*Measured gain", body, re.S)
        app = app.group(1).lower() if app else ""
        for label, words in APPLICABILITY.items():
            if not any(w in app for w in words):
                warnings.append(f"{m.group(1)}: applicability does not mention {label}")
        words = len(body.split())
        if words < a.min_words:
            warnings.append(f"{m.group(1)}: only {words} words")
        if words > a.max_words:
            warnings.append(f"{m.group(1)}: {words} words (long)")

    # Each entry belongs to the PR whose "## #<N>:" heading precedes it.
    prs = list(PR_RE.finditer(text))
    entry_pr = {}
    for m in entries:
        before = [p for p in prs if p.start() < m.start()]
        if before:
            entry_pr[m.group(1)] = int(before[-1].group(1))
        elif prs:
            errors.append(f"{m.group(1)}: entry is not inside a '## #<N>:' PR section")
    if not prs:
        warnings.append("no '## #<N>: <title>' PR sections")

    # The summary table is the one under "## Summary" (the applicability matrices also start rows with IDs).
    sm = re.search(r"^## Summary\n", text, re.M)
    if sm:
        nxt = re.search(r"^## ", text[sm.end() :], re.M)
        summary_text = (
            text[sm.end() : sm.end() + nxt.start()] if nxt else text[sm.end() :]
        )
    else:
        errors.append("no '## Summary' section")
        summary_text = ""
    summary = SUMMARY_RE.findall(summary_text)
    summary_ids = {i for i, _ in summary}
    for eid, pr in summary:
        if eid in entry_pr and pr and int(pr) != entry_pr[eid]:
            errors.append(
                f"{eid}: summary row says #{pr}, entry is in #{entry_pr[eid]}'s section"
            )
        if prs and not pr:
            errors.append(f"{eid}: summary row has no PR column")

    for m in re.finditer(r"^\| Changed by \| (.*) \|$", text, re.M):
        named = re.findall(r"\b([A-Z]+\d+)\b", m.group(1))
        line = text.count("\n", 0, m.start()) + 1
        if not named or not set(named) <= set(ids):
            errors.append(
                f"line {line}: 'Changed by' must name existing entries: {m.group(1)!r}"
            )
    missing = set(ids) - summary_ids
    extra = summary_ids - set(ids)
    if extra:
        errors.append(f"summary rows without an entry: {sorted(extra)}")
    if missing:
        errors.append(f"entries missing from the summary table: {sorted(missing)}")

    # With --pr, code paths and switch names are checked in that PR's section only.
    scope = text
    if a.pr is not None:
        own = [p for p in prs if int(p.group(1)) == a.pr]
        if not own:
            errors.append(f"no '## #{a.pr}:' section")
        else:
            nxt = re.search(r"^## ", text[own[0].end() :], re.M)
            scope = (
                text[own[0].start() : own[0].end() + nxt.start()]
                if nxt
                else text[own[0].start() :]
            )

    paths = tree_paths(a.repo, a.rev)
    if paths is not None:
        top = {p.split("/")[0] for p in paths}
        other = set()
        for path in sorted(set(PATH_RE.findall(scope))):
            if path.split("/")[0] not in top:
                other.add(
                    path
                )  # another repo's path (e.g. an SGLang file named as an alternative)
            elif not path_exists(path, paths):
                errors.append(f"path not in {a.rev}: {path}")
        for path in sorted(other):
            print(f"note: not checked (top-level dir not in {a.rev}): {path}")

    for rx, what in LEAKS:
        for m in rx.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            errors.append(f"line {line}: {what}: {m.group(0)!r}")

    # Switch names the doc cites should exist in the tree. Names built at run time (f-strings) show up
    # here too, so this is a warning: confirm each by reading the code.
    if a.repo:
        for prefix in a.env_prefix:
            for name in sorted(
                set(re.findall(rf"\b{re.escape(prefix)}[A-Z0-9_]+", scope))
            ):
                # Search code only: once the doc is committed, the tree also holds the doc itself.
                hit = subprocess.run(
                    [
                        "git",
                        "-C",
                        a.repo,
                        "grep",
                        "-q",
                        name,
                        a.rev,
                        "--",
                        ":(exclude)*.md",
                    ],
                    capture_output=True,
                )
                if hit.returncode != 0:
                    warnings.append(f"switch not found verbatim in {a.rev}: {name}")

    # Campaign labels belong in the Trace row; units and noise use one spelling.
    style = [
        (re.compile(r"(?<=[0-9]) ?us\b"), "write µs"),
        (re.compile(r"\+-(?=[0-9])"), "write ±"),
    ]
    if a.label_re:
        style.append((re.compile(a.label_re), "campaign label outside a table row"))
    for no, line in enumerate(text.splitlines(), 1):
        if line.startswith("|") or line.startswith("<!--"):
            continue
        for rx, what in style:
            m = rx.search(line)
            if m:
                warnings.append(f"line {no}: {what}: {m.group(0)!r}")

    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("error:", e)
    print(f"{len(ids)} entries, {len(errors)} errors, {len(warnings)} warnings")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
