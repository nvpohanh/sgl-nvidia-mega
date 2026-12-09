#### <ID>. <Plain-English title>

| | |
| --- | --- |
| Phase | <e.g. target verify: KDA layers / DFlash round: accept / draft: corrector> |
| Code | `<repo-relative path>` (`<main class or function>`), ... |
| Default | <on / off>; switch: `<ENV_NAME>` (development A/B, to be removed) or none |
| Numerics | <bitwise / reduction order only / changes arithmetic (state the equivalence test)> |
| Served shapes | <rows, requests, block sizes, TP/DCP/EP, GPU> |
| Depends on | <other entry IDs, upstream PRs> or none |
| Trace | <campaign group id and labels>; original commits `<sha10>`, ... |

<!-- A later PR that changes or replaces this technique adds a last row to the table above:
     | Changed by | <new ID> (#<N>): <what changed> |  (do not copy this comment) -->

**What it does.** <2-4 sentences>

**Why it helps.** <the cost it removes and why that cost mattered at this shape. For a technique that did
not help, keep this heading and start "It was expected to ..."; a "Why it did not." paragraph may follow.>

**Constraints and drawbacks.**
- <shape / arch / parallelism / memory / numerics / maintenance / failure mode>

**Applicability.**
- Problem sizes: <rows, batch, block size, context>
- Parallel configs: <TP, DCP, EP, PD roles>
- Concurrency: <where it wins and where it stops helping>
- Other models: <which model features it relies on; which other models have them>
- To generalize: <the concrete code changes or measurements needed>

**Measured gain.** <numbers + setup; alone or combined; or "Not measured alone; expected ... because ...">

**Alternatives.**
- <Alternative>: pros ...; cons ....
- <Alternative>: pros ...; cons ....

**Is this the best approach?** <position + reasoning + when it would change>
