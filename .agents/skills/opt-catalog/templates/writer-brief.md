# Writer brief: per-optimization catalog for <PR or stack>

<!-- Fill every <...>. Keep the seven questions, the entry format and the writing rules as they are. -->

## Goal

<PR> (<one line: what the stack is, how many commits, which model / hardware>) needs a doc that lists **each
optimization individually**, so that later someone can pick a few and generalize them to other problem
sizes, parallel configs, concurrencies or models. You write one cluster of entries. The parent assembles
all clusters into this PR's section of `<doc path>` (one top-level section per PR) and writes the scope,
summary rows, applicability matrix and dependencies.

Every entry must answer, honestly and concretely:
1. What does the optimization do?
2. Why does it help (which time, wait, launch, memory traffic or collective it removes, and why that
   mattered at this shape)?
3. What are its constraints and drawbacks (shapes, GPU arch, parallelism, memory, numerics, switches,
   maintenance cost, failure modes)?
4. Is it applicable to other problem sizes, parallel configs, concurrencies and models? Name the concrete
   thing in the code that limits it and what it would take to lift the limit.
5. What is the measured (or expected) gain? Give the setup, and say whether it was measured alone or
   together with other changes.
6. What alternatives could get similar perf, with pros and cons of each?
7. Is the current approach the best one, and why (or why not, and when the answer flips)?

## Inputs (read-only: do not modify repos, push, or post anywhere)

- Inventory: `<inventory.md>` (groups / commits, files, numerics, switches, dependencies, evidence rows).
- Code: `<repo path>`, revision `<rev>` (the tree the doc describes).
  - Read the code with `git show <rev>:<path>`, not from the work tree; another session may switch the
    work tree's branch.
  - Run `git show <sha>` on the original commits for their messages. They are the primary source for
    "what" and "why".
- Upstream alternatives: `<main branch / other PRs / other repos to compare against>`.
- Evidence: `<campaign / benchmark dirs, PR bodies, profiles>`.
- Existing prose: `<model page or design doc>`. Repo rules: `<AGENTS.md / CONTRIBUTING>`.
- Earlier sections of the doc, if it exists: `<doc path>`. Use the same phase names and prefixes.
  The entries of earlier PRs that this PR changes are `<IDs, or none>`. Read them; your entry for the
  change says what changed against them and why, and the parent adds a "Changed by" row to them. Do not
  rewrite earlier entries.

## Glossary

<model shape (layers, attention types, MoE, precision), hardware, notation used in commit messages and
evidence (block sizes, row counts, parallel layout names), what "the round" / "the step" means, and how
the numbers were measured (which builds, forced acceptance or not).>

## The other clusters

<one line per cluster: ID prefix, phase, and the campaign groups or commits it owns. Writers cite another
cluster's work as "<PREFIX> cluster (<group id>)"; the parent replaces that with the entry ID.>

## What counts as one entry

One entry = one **reusable technique**.
- Split a bundled group into its independent techniques.
- Merge pure tuning / table extensions into the technique they tune, unless the tuning method is the lesson.
- A bug fix gets its own short entry only when it carries a constraint future users must know.
- Coverage extensions are entries only when they needed a new technique.
- A technique that was built and measured but not adopted gets an entry only if its lesson is reusable;
  otherwise list it in your final reply for the "Tried and not adopted" table.

## Entry format

Copy `templates/entry.md` from the skill exactly:
- Keep every heading, even for a technique that did not help.
- Keep all five Applicability labels, in order, even when the answer is short ("as DRF9", "independent of
  it"). Two may share a line ("Problem sizes and concurrency: ...").

## Writing rules

- Plain English, short sentences. Spell out mechanisms ("one kernel instead of 75 launches").
- **Numbers.**
  - Always give the setup; mark combined results; never invent numbers ("expected ..., because ...").
  - Units: µs and ms; ± for noise.
  - A negative delta is faster, in the text and in the summary line.
- **Labels.** Campaign labels (build names, lever and round codes, group ids) and original commit SHAs go
  in the Trace row only. In the body, say what the change did ("this change alone"), not its code name.
- No internal task ids, local paths or `@` mentions. Write PRs as `<org>/<repo>#N`; a bare `#N` means
  the repo the doc lives in. Repository files do not autolink either form; the section's scope links the
  PR itself.
- Repo-relative code paths that exist in `<rev>`.
- At least two real alternatives when they exist (stock path, other kernel or schedule, library kernel,
  other framework's approach, other contributors' implementation, compiler / graph-level approach).
- "Is this the best approach?" takes a position, with the conditions under which it changes.
- 300-700 words per entry; a measurement table may add more.
- Name development switches honestly and opt-in paths no measured run used.

## Output

Write to `<sections dir>/<cluster>.md`, starting with `<!-- cluster: <name> -->`.
- IDs are `<PREFIX><n>` (no hyphen), in reading order, starting at `<next free number per prefix>` (the
  doc's IDs are unique across PRs; a new doc starts at 1).
- Entry headings are `#### <ID>. <title>` (the PR's section is `##`, its phases `###`).
- End with:

```summary
<ID> | <short title> | <phase> | <default on/off> | <gain, one short phrase> | <beyond this model: yes / partly / no> | <numerics>
```

Final reply:
- the entry IDs with titles;
- what you merged, split or left out, and why;
- tried-and-dropped paths you found;
- for each earlier entry your entries change: its ID and a one-line "Changed by" text;
- facts you could not verify;
- anything wrong elsewhere that you noticed: stale docs, missing tests, inventory errors.
