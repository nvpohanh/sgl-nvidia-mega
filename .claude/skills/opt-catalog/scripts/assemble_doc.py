#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Assemble one PR's section of a per-optimization catalog doc from a frame and the writers' section files.

The doc has a front matter (intro, how to read, glossary, summary table, adding a PR) and then one
top-level section per PR, headed "## #<N>: <title>". The frame is the hand-written part. It holds:

  <!-- include: sections/kda.md -->  replaced by that section file without its
                                     "<!-- cluster: ... -->" line and its ```summary block
  <!-- summary-table -->             (new doc only) replaced by the summary table

Each summary line in a section file is
  ID | short title | phase | default | gain | beyond <model> | numerics
(the format the writer brief asks for). The script adds the PR column, linked to the PR's section, and
links each ID to its "#### <ID>. <title>" heading.

Two modes:
  New doc: the frame is the front matter plus the first PR's section.
    assemble_doc.py frame.md --pr 141 --model K3.1 -o docs/models/kimi_k31_optimizations.md
  Add a PR: the frame is only the "## #<N>: ..." section. It is appended at the end of the doc, and its
  summary rows are appended to the doc's summary table. IDs already in the doc are refused.
    assemble_doc.py pr-frame.md --pr 160 --model K3.1 --append-to docs/models/kimi_k31_optimizations.md
"""

import argparse
import os
import re
import sys

SUMMARY_BLOCK = re.compile(r"^```summary\n(.*?)^```\n?", re.M | re.S)
INCLUDE = re.compile(r"^<!-- include: (\S+) -->$", re.M)
CLUSTER = re.compile(r"^<!-- cluster: .*? -->\n", re.M)
HEADING = re.compile(r"^#{3,4} ([A-Z]+-?\d+)\. (.+)$", re.M)
SUMMARY_ROW = re.compile(r"^\| \[?([A-Z]+-?\d+)(?:\]\(#[^)]*\))? \|", re.M)


def github_anchor(heading):
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def entry_ids(text):
    return [i for i, _ in HEADING.findall(text)]


def table_header(model):
    return (
        f"| ID | PR | Optimization | Phase | Default | Measured gain | Beyond {model} | Numerics |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("frame")
    p.add_argument("--pr", required=True, type=int, help="the PR the section is for")
    p.add_argument(
        "--model", default="this model", help="label for the 'Beyond <model>' column"
    )
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("-o", "--output", help="write a new doc")
    out.add_argument("--append-to", help="append the PR's section to this doc")
    a = p.parse_args()

    base = os.path.dirname(os.path.abspath(a.frame))
    frame = open(a.frame).read()
    rows, problems = [], []

    pr_heading = re.search(rf"^## (#{a.pr}: .+)$", frame, re.M)
    if not pr_heading:
        sys.exit(f"problem: the frame has no '## #{a.pr}: <title>' heading")
    pr_cell = f"[#{a.pr}](#{github_anchor(pr_heading.group(1))})"

    def include(m):
        path = os.path.join(base, m.group(1))
        text = open(path).read()
        headings = {i: t for i, t in HEADING.findall(text)}
        found = set()
        for block in SUMMARY_BLOCK.findall(text):
            for line in block.strip().splitlines():
                cells = [c.strip() for c in line.split("|")]
                if len(cells) != 7:
                    problems.append(
                        f"{m.group(1)}: summary line needs 7 cells: {line!r}"
                    )
                    continue
                eid = cells[0]
                if eid not in headings:
                    problems.append(
                        f"{m.group(1)}: summary ID {eid} has no '#### {eid}.' heading"
                    )
                    continue
                found.add(eid)
                anchor = github_anchor(f"{eid}. {headings[eid]}")
                rows.append([f"[{eid}](#{anchor})", pr_cell] + cells[1:])
        for eid in sorted(set(headings) - found):
            problems.append(f"{m.group(1)}: entry {eid} has no summary line")
        text = SUMMARY_BLOCK.sub("", CLUSTER.sub("", text))
        return text.strip() + "\n"

    section = INCLUDE.sub(include, frame)
    new_rows = "".join("| " + " | ".join(r) + " |\n" for r in rows)

    if a.output:
        if "<!-- summary-table -->" not in section:
            problems.append("frame has no <!-- summary-table --> marker")
        table = table_header(a.model) + new_rows
        body = section.replace("<!-- summary-table -->", table.rstrip("\n"))
        target = a.output
    else:
        doc = open(a.append_to).read()
        if re.search(rf"^## #{a.pr}: ", doc, re.M):
            sys.exit(f"problem: {a.append_to} already has a section for #{a.pr}")
        clash = {r[0][1:].split("]")[0] for r in rows} & set(entry_ids(doc))
        if clash:
            problems.append(f"IDs already in the doc: {sorted(clash)}")
        # Append the rows after the last row of the table under "## Summary".
        s = re.search(r"^## Summary\n", doc, re.M)
        if not s:
            sys.exit(f"problem: {a.append_to} has no '## Summary' section")
        nxt = re.search(r"^## ", doc[s.end() :], re.M)
        end = s.end() + (nxt.start() if nxt else len(doc) - s.end())
        last = None
        for m in SUMMARY_ROW.finditer(doc, s.end(), end):
            last = m
        if not last:
            sys.exit("problem: no summary rows found under '## Summary'")
        cut = doc.index("\n", last.start()) + 1
        body = doc[:cut] + new_rows + doc[cut:].rstrip("\n") + "\n\n" + section
        target = a.append_to

    if a.append_to and problems:
        for msg in problems:
            print("problem:", msg)
        sys.exit(f"left {target} unchanged")
    body = re.sub(r"\n{3,}", "\n\n", body)
    with open(target, "w") as f:
        f.write(body.rstrip("\n") + "\n")
    for msg in problems:
        print("problem:", msg)
    print(f"wrote {target}: #{a.pr}, {len(rows)} summary rows")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
