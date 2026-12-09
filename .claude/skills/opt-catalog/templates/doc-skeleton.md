# <Model> megakernel optimizations, one by one

<!-- The front matter of a new doc, docs/models/<model>_optimizations.md, linked from the model page. Write it
once, when the first PR's section is written; later PRs append a section (templates/pr-section.md) and touch
the front matter only to list their section and to add a prefix or glossary term. -->

<2-3 sentences: what the doc covers (the model's megakernel, technique by technique) and what it is for:
picking optimizations to reuse at other problem sizes, parallel configs, concurrencies or models.>

Each pull request that adds or changes <model> optimizations has its own top-level section, in the order the
PRs merge. [Adding a PR's optimizations](#adding-a-prs-optimizations) says how a later PR adds its section.
The sections so far:
- [#<N>: <title>](#<anchor>): <entry count> entries for <what it serves>.

Start with the [summary](#summary), then a section's "Picking optimizations to reuse".

## How to read this doc

- Sections: a PR's section starts with its scope, results and measurement setup, then reuse guidance,
  dependencies, the entries by phase, tried-and-dropped work and sources.
- Entries: one per reusable technique, each answering the same questions (what it does, why it helps,
  constraints and drawbacks, applicability, measured gain, alternatives, whether it is the best approach).
- IDs: one prefix per phase, unique across the doc; a later PR continues the numbers.
- Entries describe the code as their PR merged it; a later change is a new entry plus a "Changed by" row on
  the earlier one.
- What a gain covers (alone vs combined; gains from different builds do not add up).
- Numerics classes: bitwise; reduction order only; changes arithmetic (with the equivalence test).
- Development switches named in entries are A/B switches slated for removal; the Default row is what ships.
- The Trace row: the original commits and their development labels; each section says where they are.

## Glossary

<model shape, notation (block sizes, rows, requests), parallel layouts, phases of a step or round>

## Summary

One row per entry, in section order. The PR column links to the PR's section.

<!-- summary-table -->
<!-- assemble_doc.py replaces the marker above with
| ID | PR | Optimization | Phase | Default | Measured gain | Beyond <model> | Numerics |, one row per entry,
linked to its heading. Later PRs append rows (assemble_doc.py --append-to). -->

## Adding a PR's optimizations

<The rules for a later PR: append a "## #<N>: <title>" section with the same parts; continue the ID numbers;
append summary rows; for a changed technique, a new entry plus a "Changed by" row and "(changed by <ID>)" on
the earlier entry's summary row; state the scope; check with check_doc.py --pr <N>. Copy them from
docs/models/kimi_k31_optimizations.md.>

<!-- The first PR's section (templates/pr-section.md) follows. -->
