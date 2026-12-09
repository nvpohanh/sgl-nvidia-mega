# <Model>: optimizations in <PR / stack>, one by one

<!-- The doc lives next to the model page (e.g. docs/models/<model>_optimizations.md) and the model page links
to it. Sections in this order. -->

<2-4 sentences: what the stack serves (model, hardware, parallel layouts, concurrency range), the end-to-end
result in one line with its setup, and what this doc is for: picking optimizations to reuse elsewhere.>

## How to read this doc

- One entry per reusable technique, grouped by the phase it speeds up. Each entry answers the same questions:
  what it does, why it helps, constraints and drawbacks, applicability, measured gain, alternatives, and
  whether the approach is the best one.
- Measurement provenance: <builds, hardware, workload, forced acceptance or not, alone vs combined>.
- Numerics classes: bitwise; reduction order only; changes arithmetic (with the equivalence test).
- Development switches named in entries are A/B switches slated for removal; the default is what ships.

## Glossary

<model shape, notation (block sizes, rows, requests), parallel layouts, phases of a step or round>

## Summary

<!-- summary-table -->
<!-- assemble_doc.py replaces the marker above with the table built from the sections' summary blocks:
| ID | Optimization | Phase | Default | Measured gain | Beyond <model> | Numerics |, one row per entry,
linked to its heading. -->

## Picking optimizations to reuse

<Applicability matrix: rows = entries (or groups), columns = other row counts / batch, other TP/DCP/EP,
other concurrency, other GPU arch, other models; cells yes / with work / no. Then short guidance:
which entries are generic building blocks (communication patterns, launch fusion, overlap, prefetch),
which are tied to this model's shape, and which depend on each other.>

## Dependencies between entries

<bullet list or small graph: X needs Y; X and Y conflict; X only matters when Y is on>

## <Phase 1>

<!-- include: sections/<cluster1>.md -->

## <Phase 2>

<!-- include: sections/<cluster2>.md -->

...

## Tried and not adopted

<techniques present in the code but off by default, or measured and dropped, with the reason>

## Sources

<where the evidence lives, in terms a reader outside the team can follow: PRs, linked issues, published
results; no local paths>
