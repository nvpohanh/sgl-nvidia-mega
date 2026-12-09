#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Assemble a per-optimization catalog doc from a frame and the writers' section files.

The frame is the hand-written part of the doc (intro, how to read, glossary, reuse guidance,
dependencies, tried-and-not-adopted, sources). It holds two kinds of markers:

  <!-- summary-table -->             replaced by the summary table built from every section's
                                     ```summary block, in include order, linked to the headings
  <!-- include: sections/kda.md -->  replaced by that section file without its
                                     "<!-- cluster: ... -->" line and its ```summary block

Paths in include markers are relative to the frame file. Each summary line is
  ID | short title | phase | default | gain | beyond <model> | numerics
(the format the writer brief asks for).

Example:
  assemble_doc.py frame.md -o docs/models/kimi_k31_optimizations.md --model K3.1
"""

import argparse
import os
import re
import sys

SUMMARY_BLOCK = re.compile(r"^```summary\n(.*?)^```\n?", re.M | re.S)
INCLUDE = re.compile(r"^<!-- include: (\S+) -->$", re.M)
CLUSTER = re.compile(r"^<!-- cluster: .*? -->\n", re.M)
HEADING = re.compile(r"^### ([A-Z]+-?\d+)\. (.+)$", re.M)


def github_anchor(heading):
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("frame")
    p.add_argument("-o", "--output", required=True)
    p.add_argument(
        "--model", default="this model", help="label for the 'Beyond <model>' column"
    )
    a = p.parse_args()

    base = os.path.dirname(os.path.abspath(a.frame))
    frame = open(a.frame).read()
    rows, problems = [], []

    def include(m):
        path = os.path.join(base, m.group(1))
        text = open(path).read()
        headings = {i: t for i, t in HEADING.findall(text)}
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
                        f"{m.group(1)}: summary ID {eid} has no '### {eid}.' heading"
                    )
                    continue
                anchor = github_anchor(f"{eid}. {headings[eid]}")
                rows.append([f"[{eid}](#{anchor})"] + cells[1:])
        missing = set(headings) - {r[0][1:].split("]")[0] for r in rows}
        for eid in sorted(missing):
            problems.append(f"{m.group(1)}: entry {eid} has no summary line")
        text = SUMMARY_BLOCK.sub("", CLUSTER.sub("", text))
        return text.strip() + "\n"

    body = INCLUDE.sub(include, frame)
    header = f"| ID | Optimization | Phase | Default | Measured gain | Beyond {a.model} | Numerics |\n"
    header += "| --- | --- | --- | --- | --- | --- | --- |\n"
    table = header + "".join("| " + " | ".join(r) + " |\n" for r in rows)
    if "<!-- summary-table -->" not in body:
        problems.append("frame has no <!-- summary-table --> marker")
    body = body.replace("<!-- summary-table -->", table.rstrip("\n"))
    body = re.sub(r"\n{3,}", "\n\n", body)

    with open(a.output, "w") as f:
        f.write(body)
    for msg in problems:
        print("problem:", msg)
    print(f"wrote {a.output}: {len(rows)} summary rows")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
