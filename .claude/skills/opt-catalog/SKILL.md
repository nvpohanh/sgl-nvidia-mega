---
name: opt-catalog
description: Write a per-optimization doc for a large megakernel performance PR or optimization stack in sgl-nvidia-mega (docs/models/<model>_optimizations.md). The doc lists each optimization individually with what it does, why it helps, constraints and drawbacks, applicability to other problem sizes / parallel configs / concurrencies / models, measured or expected gain, alternatives with pros and cons, and whether the approach is the best one. The skill inventories the stack's commits and evidence, fans the entries out to writer subagents by phase, assembles the doc with a summary table, applicability matrix and dependency map, checks it with a script, and adds it to the PR next to the model page. Use when asked to run /opt-catalog, to document each optimization of a PR or stack individually, to write an optimization catalog so optimizations can be generalized to other sizes or models, or to update a PR with such a doc.
---

# Per-optimization doc for a megakernel stack

Write a doc that lists every optimization of a performance PR or stack **individually**, so that later
someone can pick a few and generalize them to other problem sizes, parallel configs, concurrencies or
models. The reference is [`docs/models/kimi_k31_optimizations.md`](../../../docs/models/kimi_k31_optimizations.md):
52 entries in 6 phases, from a stack of about 100 commits.

Each entry answers seven questions:
1. what it does;
2. why it helps;
3. constraints and drawbacks;
4. applicability (problem sizes, parallel configs, concurrency, other models, and what it takes to
   generalize);
5. measured or expected gain;
6. alternatives with pros and cons;
7. whether the current approach is the best, and why.

Files of this skill (paths relative to this directory):
- `templates/writer-brief.md`: the brief each writer subagent gets.
- `templates/entry.md`: the exact entry format.
- `templates/doc-skeleton.md`: the doc's section order.
- `scripts/collect_stack.py`: inventories a commit range (messages, files, added env switches, tests).
- `scripts/assemble_doc.py`: builds the doc from a hand-written frame and the writers' section files,
  including the summary table.
- `scripts/check_doc.py`: validates the finished doc (entry structure, summary coverage, code paths,
  switch names, leaks, style).

Keep the working files (inventory, filled brief, frame, sections) in a directory outside the repository.
Only the finished doc and the model-page link are committed.

## 1. Scope it

Settle these before writing; ask only for what you cannot find.

- **The stack.**
  - The PR(s), and the original commits behind a squash. Original commit messages are the best design
    notes; find them on the source branch the stack was squashed from.
  - The revision the doc describes. This is the PR head, not the pre-port commits.
- **Where the doc goes.** `docs/models/<model>_optimizations.md`, linked from `docs/models/<model>.md`.
  Per `AGENTS.md`, per-model detail lives on the model's pages, not in the README.
- **Evidence.**
  - Benchmark A/B logs, profiles (nsys), PR bodies, and any campaign summary that maps commits to
    measurements.
  - Write down how the numbers were measured: builds, hardware, workload, forced acceptance or not,
    alone or combined.
- **Alternatives to compare against.**
  - SGLang's stock path.
  - Other implementations of the same idea: other models' packages here, other PRs, `main`.
  - Library kernels (FlashInfer, DeepGEMM, cuBLAS, NCCL), and other frameworks (vLLM, TensorRT-LLM).

## 2. Build the inventory

1. Get each commit's message, files, added env switches and tests:
   `scripts/collect_stack.py --repo <repo> --range <base>..<tip> --no-merges` (or `--shas ...`).
   If the stack's history already groups the commits (a campaign or PR-group map), use that grouping.
2. Add work that is in the PR but not in the commit range: code moved in from SGLang, fixes made during
   a port, and the companion SGLang PRs.
3. Decide the entries. One entry is one **reusable technique**:
   - split bundled groups into their independent techniques;
   - fold pure tuning and table extensions into the technique they tune;
   - give a bug fix its own entry only when it carries a constraint future users must know;
   - treat coverage extensions as entries only when they needed a new technique.
4. Cluster the entries by the phase they speed up: 5-8 clusters of about 4-12 entries each. Give each
   cluster an ID prefix (for example `RND`, `DRF`, `IDX`, `DCP`, `KDA`, `MOE`).
5. Write `inventory.md`: per group or commit, the SHAs, subjects, files, numerics class, switches,
   dependencies and evidence.

## 3. Fan out the writers

- Fill `templates/writer-brief.md` and save it next to the inventory:
  - goal, inputs and glossary;
  - the evidence's measurement conditions;
  - "The other clusters": each prefix and the groups it owns, so writers can point across clusters.
- Launch one writer subagent per cluster in a single message, in the background. Each prompt:
  - points at the brief;
  - names the cluster, its ID prefix and its output file;
  - lists the groups and items it owns, including which half of a split group is its own;
  - names the alternatives worth comparing for that cluster (stock files, upstream PRs, other repos);
  - is read-only: no repo writes, no pushes, no GitHub posts, no heavy test runs.
- Writers end their file with a ```` ```summary ```` block, one line per entry; the parent builds the
  summary table from those blocks.
- A cluster takes a writer 25-40 minutes. Draft the frame (step 5) meanwhile. Writers run long (often
  500-1,000 words an entry); keep the detail unless it repeats.

## 4. Review each section

Read every returned section in full, and the writer's final reply. Check:
- **Claims against the code:**
  - spot-check the defaults, switch names, row caps and served shapes in the target revision with
    `git grep` / `git show <rev>:<path>`;
  - every `Code` path must exist there.
- **Numbers against the evidence:**
  - setup stated, combined results marked, nothing invented;
  - pre-port or pre-rebase measurements labelled as such.
- **Consistency across writers.** Writers drift even with one brief.
  - ID style (`KDA1`, not `KDA-1`); units (µs, ±);
  - sign of gains (negative = faster) in both the text and the summary lines;
  - the five Applicability labels;
  - the standard section names (a technique that failed still has "Why it helps.").
- **Cross-references:**
  - a writer citing another cluster's work by a campaign group id gets the entry ID instead;
  - a group split across writers is described once per half, with cross-references, not twice.
- **Honest answers:**
  - alternatives are real options, not strawmen;
  - "best?" takes a position and says when it flips;
  - tried-and-dropped or opt-in paths are named.
- **Plain English:**
  - campaign code names (build tags, lever codes) only in the Trace row;
  - no `@` mentions, local paths or internal task ids;
  - a bare `#N` links to this repository, so SGLang PRs are written `sgl-project/sglang#N`.
- **The writers' caveat lists** ("could not verify", "noticed elsewhere") often find real problems: a stale
  model page, a missing unit test, a binding no SGLang PR carries, an inventory error. Fix what belongs
  in the doc or the model page, and report the rest.

Fix small issues yourself. When the same edit applies in many places, use one script that asserts each old
string occurs exactly once. For large gaps, send the writer a follow-up.

## 5. Assemble

Write a `frame.md` from `templates/doc-skeleton.md`. Write the hand-written parts in it yourself, and
place two kinds of markers:
- `<!-- summary-table -->`: `scripts/assemble_doc.py` replaces it with the table built from the writers'
  `summary` blocks, each row linked to its entry;
- `<!-- include: sections/<cluster>.md -->`: replaced by that section.

Draft the intro, how-to-read, glossary and sources while the writers run. Write the reuse matrix, the
dependency map and the tried-and-dropped list after reading the sections. Then run
`scripts/assemble_doc.py frame.md -o docs/models/<model>_optimizations.md --model <short model name>`; it
exits 1 when a summary line and an entry heading do not match.

The frame's sections, in order:
1. Intro: what the stack serves, the end-to-end result with its setup, and what the doc is for.
2. How to read: entry format, ID prefixes, measurement provenance, numerics classes, what switches mean.
3. Glossary: model shape and notation.
4. Summary table: one row per entry, linked to its heading.
5. **Picking optimizations to reuse.**
   - The reusable patterns, each with its entries.
   - An applicability matrix: each entry against other row counts, parallel layouts, GPU architectures and
     models, with the first change needed to generalize it.
   - Where to start for a new model or shape.
6. Dependencies: the SGLang PRs each entry needs, the chains between entries, and the interactions to
   watch when changing one.
7. The entries, by phase. Put the entry that defines the step or round structure first (for a speculative
   round: orchestration, then the draft, then the verify layers in layer order).
8. Tried and not adopted.
9. Sources: PR links, not local paths.

Then:
- Check the doc:
  `scripts/check_doc.py docs/models/<model>_optimizations.md --repo . --rev <rev> --env-prefix SGLANG_NVIDIA_MEGAKERNEL_ --label-re '<campaign label regex>'`.
  - Fix every error.
  - Read every warning. A switch "not found verbatim" can be a name the code builds at run time; confirm
    it in the code.
- Read the assembled head (intro through the reuse section) as a reader would, and check the summary
  table's links.

## 6. Deliver

- **Model page.** Link the doc from `docs/models/<model>.md`. Fix any coverage the writers found stale.
- **Commit.** Commit the doc and the model-page change on their own, on the PR branch (for example
  `[Doc] <model>: Describe each optimization of the stack`), so they rebase apart from the code.
- **Checks.** Run `pre-commit run --all-files` before pushing, as `AGENTS.md` asks.
- **PR body.** Add a short pointer to the doc. `gh pr edit` can fail on deprecated GraphQL fields; the
  REST API works: `gh api -X PATCH repos/<org>/<repo>/pulls/<N> -F body=@file`.
- **CI.** A doc needs no GPU CI. Do not add `run-ci-sglang` labels for it.
- **Report back:**
  - the doc path and commit, and the entry count per phase;
  - what stayed unverified;
  - the entries judged not the best approach;
  - problems found outside the doc.

## Keeping it current

When the stack changes (rebases, dropped or added techniques, new measurements):
- update the affected entries and the summary table;
- keep the Trace rows, so each entry still leads to its evidence;
- re-run `check_doc.py`.
