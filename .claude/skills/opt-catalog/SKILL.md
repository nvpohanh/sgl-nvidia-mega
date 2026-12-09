---
name: opt-catalog
description: Write or extend a model's per-optimization doc in sgl-nvidia-mega (docs/models/<model>_optimizations.md), which has one top-level section per PR. Each entry describes one optimization individually - what it does, why it helps, constraints and drawbacks, applicability to other problem sizes / parallel configs / concurrencies / models, measured or expected gain, alternatives with pros and cons, and whether the approach is the best one. The skill inventories the PR's commits and evidence, fans the entries out to writer subagents by phase (or writes a small PR's entries directly), assembles the PR's section with its summary rows, applicability matrix and dependency map, appends it to the doc (or creates the doc), marks the earlier entries the PR changes, checks the doc with a script, and adds it to the PR. Use when asked to run /opt-catalog, to document each optimization of a PR or stack individually, to add a PR's optimizations to a model's optimization doc, or to update a PR with such a doc.
---

# Per-optimization doc for a megakernel PR

A model's optimization doc lists every optimization **individually**, so that later someone can pick a few
and generalize them to other problem sizes, parallel configs, concurrencies or models. The reference is
[`docs/models/kimi_k31_optimizations.md`](../../../docs/models/kimi_k31_optimizations.md).

The doc has a front matter (intro, how to read, glossary, a summary table across PRs, and the rules for
adding a PR), then **one top-level section per PR**, `## #<N>: <title>`, in merge order. A run of this
skill does one of two things:
- **New doc:** the model has no `docs/models/<model>_optimizations.md` yet. Write the front matter and the
  first PR's section.
- **Add a PR:** the doc exists. Append the PR's section, append its summary rows, and mark the earlier
  entries it changes.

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
- `templates/doc-skeleton.md`: the front matter of a new doc.
- `templates/pr-section.md`: one PR's section.
- `scripts/collect_stack.py`: inventories a commit range (messages, files, added env switches, tests).
- `scripts/assemble_doc.py`: builds a PR's section from a hand-written frame and the writers' section files,
  with its summary rows; writes a new doc or appends to an existing one.
- `scripts/check_doc.py`: validates the doc (entry structure, PR sections, summary coverage, "Changed by"
  rows, code paths, switch names, leaks, style).

Keep the working files (inventory, filled brief, frame, sections) in a directory outside the repository.
Only the doc and the model-page link are committed.

## 1. Scope it

Settle these before writing; ask only for what you cannot find.

- **The PR.**
  - Its number: the section heading needs it, so open the PR (a draft is fine) first.
  - The original commits behind a squash. Original commit messages are the best design notes; find them on
    the source branch the PR was squashed from.
  - The revision the section describes: the PR head, not pre-port commits.
- **The doc.** Does `docs/models/<model>_optimizations.md` exist? If it does, read its front matter and the
  sections of earlier PRs that touch the same code. List:
  - the earlier entries this PR changes or replaces;
  - the highest ID of each prefix, since new IDs continue from it;
  - the phase names and prefixes to reuse.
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
   If the PR's history already groups the commits (a campaign or PR-group map), use that grouping.
2. Add work that is in the PR but not in the commit range: code moved in from SGLang, fixes made during
   a port, and the companion SGLang PRs.
3. Decide the entries. One entry is one **reusable technique**:
   - split bundled groups into their independent techniques;
   - fold pure tuning and table extensions into the technique they tune;
   - give a bug fix its own entry only when it carries a constraint future users must know;
   - treat coverage extensions as entries only when they needed a new technique;
   - a change to an earlier PR's technique is a new entry that says what changed against the earlier one.
4. Cluster the entries by the phase they speed up. For a large PR, 5-8 clusters of about 4-12 entries
   each. Reuse the doc's prefixes (for example `RND`, `DRF`, `IDX`, `DCP`, `KDA`, `MOE`); add one only for a
   new phase.
5. Write `inventory.md`: per group or commit, the SHAs, subjects, files, numerics class, switches,
   dependencies, evidence, and the earlier entries it changes.

## 3. Write the entries

**A small PR** (one to three techniques): write the entries yourself from `templates/entry.md`, with the
rules of `templates/writer-brief.md`, into one section file that ends with a ```` ```summary ```` block.

**A large PR:** fan out writers.
- Fill `templates/writer-brief.md` and save it next to the inventory:
  - goal, inputs and glossary;
  - the evidence's measurement conditions;
  - for an existing doc, the earlier entries this PR changes and the next free number per prefix;
  - "The other clusters": each prefix and the groups it owns, so writers can point across clusters.
- Launch one writer subagent per cluster in a single message, in the background. Each prompt:
  - points at the brief;
  - names the cluster, its ID prefix and first number, and its output file;
  - lists the groups and items it owns, including which half of a split group is its own;
  - names the alternatives worth comparing for that cluster (stock files, upstream PRs, other repos);
  - is read-only: no repo writes, no pushes, no GitHub posts, no heavy test runs.
- Writers end their file with a ```` ```summary ```` block, one line per entry; `assemble_doc.py` builds the
  summary rows from those blocks.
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
- **Consistency across writers and with the earlier sections.** Writers drift even with one brief.
  - ID style (`KDA1`, not `KDA-1`), numbering after the doc's highest ID; units (µs, ±);
  - sign of gains (negative = faster) in both the text and the summary lines;
  - the five Applicability labels;
  - the standard section names (a technique that failed still has "Why it helps.").
- **Cross-references:**
  - a writer citing another cluster's work by a campaign group id gets the entry ID instead;
  - a group split across writers is described once per half, with cross-references, not twice;
  - an entry that changes an earlier PR's technique names that entry.
- **Honest answers:**
  - alternatives are real options, not strawmen;
  - "best?" takes a position and says when it flips;
  - tried-and-dropped or opt-in paths are named.
- **Plain English:**
  - campaign code names (build tags, lever codes) only in the Trace row;
  - no `@` mentions, local paths or internal task ids;
  - other repositories' PRs are written `sgl-project/sglang#N`; a bare `#N` means this repository.
    Repository files do not autolink either form, so the section's scope links the PR.
- **The writers' caveat lists** ("could not verify", "noticed elsewhere") often find real problems: a stale
  model page, a missing unit test, a binding no SGLang PR carries, an inventory error. Fix what belongs
  in the doc or the model page, and report the rest.

Fix small issues yourself. When the same edit applies in many places, use one script that asserts each old
string occurs exactly once. For large gaps, send the writer a follow-up.

## 5. Assemble

Write the PR's frame from `templates/pr-section.md`: the `## #<N>: <title>` heading, the hand-written parts,
and one `<!-- include: sections/<cluster>.md -->` marker under each phase heading. Draft the scope while the
writers run; write the reuse matrix, the dependencies (including those on earlier sections) and the
tried-and-dropped list after reading the sections. The section's parts, in order:
1. Scope and results: the PR (linked), what it serves, what it builds on, the end-to-end result with its
   setup, and how the numbers were measured (builds, A/B method, accuracy gate, what the Trace labels mean).
2. Picking optimizations to reuse: the reusable patterns with their entries; an applicability matrix of
   each entry against other row counts, parallel layouts, GPU architectures and models, with the first
   change needed to generalize it; where to start for a new model or shape.
3. Dependencies between entries: the SGLang PRs each entry needs, the chains between entries, and the
   interactions to watch when changing one.
4. The entries, by phase (`###` phase headings, `####` entries). Put the entry that defines the step or
   round structure first (for a speculative round: orchestration, then the draft, then the verify layers in
   layer order).
5. Tried and not adopted.
6. Sources: PR links, not local paths.

A PR with one to three techniques may drop parts 2 and 3 and say the same in the entries.

**New doc.** Put the front matter from `templates/doc-skeleton.md` before the PR's section, with the
`<!-- summary-table -->` marker under `## Summary`. Copy "Adding a PR's optimizations" from the reference doc
and adapt it. Then:
`scripts/assemble_doc.py frame.md --pr <N> --model <short model name> -o docs/models/<model>_optimizations.md`.

**Add a PR.**
`scripts/assemble_doc.py pr-frame.md --pr <N> --model <short model name> --append-to docs/models/<model>_optimizations.md`
appends the section and its summary rows, and refuses IDs the doc already has. Then edit the front matter
and the earlier sections by hand:
- add the section to the intro's list of sections;
- add any new prefix to "How to read this doc", and any new term to the glossary;
- for each earlier entry the PR changes, add a last row to its metadata table,
  `| Changed by | <new ID> (#<N>): <what changed> |`, and "(changed by <new ID>)" to its summary row's
  Optimization cell. Do not rewrite the earlier entry; fix it in place only to correct a mistake.

`assemble_doc.py` exits 1 when a summary line and an entry heading do not match.

Then:
- Check the doc:
  `scripts/check_doc.py docs/models/<model>_optimizations.md --repo . --rev <rev> --pr <N> --env-prefix SGLANG_NVIDIA_MEGAKERNEL_ --label-re '<campaign label regex>'`.
  - `--pr` checks code paths and switch names in this PR's section only; earlier sections describe the
    code as their PR merged it.
  - Fix every error.
  - Read every warning. A switch "not found verbatim" can be a name the code builds at run time; confirm
    it in the code.
- Read the new section's scope and reuse parts as a reader would, and check the summary rows' links.

## 6. Deliver

- **Model page.** Link the doc from `docs/models/<model>.md` (new doc), or update the link's description
  if it names the PRs covered. Fix any coverage the writers found stale.
- **Commit.** Commit the doc and the model-page change in the PR they describe, in a commit of their own
  (for example `[Doc] <model>: Describe each optimization of <the PR>`), so they rebase apart from the
  code.
- **Checks.** Run `pre-commit run --all-files` before pushing, as `AGENTS.md` asks.
- **PR body.** Add a short pointer to the doc's section. `gh pr edit` can fail on deprecated GraphQL
  fields; the REST API works: `gh api -X PATCH repos/<org>/<repo>/pulls/<N> -F body=@file`.
- **CI.** A doc needs no GPU CI. Do not add `run-ci-sglang` labels for it.
- **Report back:**
  - the doc path and commit, and the entry count per phase;
  - the earlier entries marked "Changed by";
  - what stayed unverified;
  - the entries judged not the best approach;
  - problems found outside the doc.

## Keeping it current

- **Before the PR merges,** update its own section when it changes (rebases, dropped or added techniques,
  new measurements): the affected entries, the summary rows, and the Trace rows, so each entry still leads
  to its evidence. Re-run `check_doc.py --pr <N>`.
- **After it merges,** its section changes only through later PRs' "Changed by" rows, or to fix a mistake.
