## #<N>: <Title>

<!-- One PR's section. Appended at the end of the doc (assemble_doc.py --append-to), or placed after the front
matter for a new doc. The heading must start with "## #<N>: ". A PR with one or two techniques may drop
"Picking optimizations to reuse" and "Dependencies between entries" and say the same in the entries. -->

### Scope and results

<[org/repo#N](https://github.com/org/repo/pull/N) adds these optimizations. What it serves (model, hardware,
parallel layouts, concurrency range); what it builds on; the end-to-end result in a line or a short list,
with its setup.>

**How the numbers were measured.**
- Setup: <hardware, model, serving stack, workload>.
- Builds: <which builds; measured before or after a port or rebase>.
- A/B method: <alternating builds, forced acceptance or not, repeats>.
- Accuracy: <the gate the points passed>.
- Trace rows: <what the development labels mean; which branch holds the original commits>.

### Picking optimizations to reuse

<Building blocks: the reusable patterns, each with its entries. Applicability matrix: each entry against other
row counts, parallel layouts, GPU architectures and models, with the first change needed to generalize it.
Where to start for a new model or shape.>

### Dependencies between entries

<The SGLang PRs each entry needs; chains between entries (A -> B: B needs A), including entries of earlier
sections; the interactions to watch when changing one.>

### <Phase 1>

<!-- include: sections/<cluster1>.md -->

### <Phase 2>

<!-- include: sections/<cluster2>.md -->

...

### Tried and not adopted

<Techniques built or measured and dropped, or present behind a switch and off, with the result and their
status in this PR.>

### Sources

<The PR and its companions (SGLang PRs), where the original commits are, published results. Links a reader
outside the team can follow; no local paths.>
