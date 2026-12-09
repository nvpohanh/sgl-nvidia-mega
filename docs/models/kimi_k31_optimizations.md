# Kimi K3.1 megakernel optimizations, one by one

This doc describes the optimizations of the Kimi K3.1 megakernel (`sgl_nvidia_mega/kimi_k31`) one technique
at a time. The [model page](kimi_k31.md) says what is served; this doc says how, and why. It is written for
reuse: each entry says what ties it to K3.1's shapes and what it would take to carry it to other problem
sizes, parallel configs, concurrencies or models.

Each pull request that adds or changes K3.1 optimizations has its own top-level section, in the order the
PRs merge. [Adding a PR's optimizations](#adding-a-prs-optimizations) says how a later PR adds its section.
The sections so far:
- [#141: The mid-curve DFlash stack](#141-the-mid-curve-dflash-stack): 52 entries for the DFlash2 "Domino"
  speculative decode at TP8/DCP8 and TP16/DCP16, with 1 to 12 requests on a decode worker.

K3.1 PRs merged before #141 have no section yet; they can be added the same way.

Start with the [summary](#summary), then a section's "Picking optimizations to reuse".

## How to read this doc

- **Sections.** A PR's section starts with its scope, its end-to-end results and how its numbers were
  measured. Then come:
  - picking its optimizations to reuse: building blocks, an applicability matrix and where to start;
  - the dependencies between its entries and on SGLang PRs;
  - its entries, grouped by the phase of the decode round they speed up;
  - what it tried and did not adopt, and its sources.
- **Entries.** One entry per reusable technique. Every entry has the same parts:
  - a metadata table: phase, code, default, numerics, served shapes, dependencies, trace;
  - what it does; why it helps; constraints and drawbacks;
  - applicability: problem sizes, parallel configs, concurrency, other models, and what to change to
    generalize it;
  - measured gain; alternatives with pros and cons; and whether the approach is the best one.
- **IDs.** The prefix names the phase: RND (the DFlash round), DRF (the Domino draft), IDX (the DSA indexer
  and MLA projections), DCP (sparse attention under DCP), KDA (KDA layers and commit), MOE (MoE). IDs are
  unique across the doc. A later PR continues the numbers (the next MoE entry is MOE7) and may add a prefix
  for a new phase.
- **Entries describe the code as their PR merged it.** Code paths, defaults and numbers are those of that
  PR. When a later PR changes or replaces a technique, it describes the change in its own entry, and the
  earlier entry gets a "Changed by" row that points to it.
- **What a gain covers.**
  - A gain is for that change against its parent build unless the entry says "combined".
  - Gains measured at different points of a stack do not add up. Gains from different PRs were measured
    on different builds.
  - **ms/step** is the decode step: one round of draft, verify, accept and commit for the whole batch.
- **Numerics classes.**
  - *Bitwise:* the same bits as the path it replaces.
  - *Reduction order only:* the same math with a different floating-point summation order, so results
    match within tolerance.
  - *Changes arithmetic:* for example, the sampled accept, which keeps the output distribution but not the
    same random draws.
- **Switches.** `SGLANG_NVIDIA_MEGAKERNEL_*` names in entries are development A/B switches. Per `AGENTS.md`,
  they become constants or per-shape decisions before merge. The Default row says what ships.
- **Outside the served shapes,** every path falls back to SGLang's own kernels and logs the reason once.
- **The Trace row** names the original commits behind an entry and the labels they carried during
  development. Each section says where those commits are. `git show <sha>` prints the design note in the
  commit message.

## Glossary

**The model and the hardware**
- **Kimi K3.1:** 93 decoder layers.
  - 24 MLA layers, each with a DSA sparse indexer that picks the top 2,048 keys for each query.
  - 69 KDA (Kimi Delta Attention, linear attention) layers.
  - MXFP4 routed experts plus a shared expert.
- **GB300:** SM103, 152 SMs, 72 GPUs in one NVLink domain (NVL72). The code calls a full one-CTA-per-SM grid
  "one wave".

**Speculative decoding (DFlash)**
- **DFlash** is block speculative decoding.
  - A draft proposes a block of K tokens. The target verifies the K tokens plus the last accepted token (the
    anchor), so a request has **K + 1 verify rows**: 8 rows with 7 drafted tokens, 6 with 5, 5 with 4.
  - "b3" means three requests in the batch, so 18 verify rows with 5 drafted tokens.
  - The verify envelope is 64 rows.
- **A round** is draft → verify → accept → KDA commit → aux append. "Aux append" writes the verified context
  into the draft model's KV cache.
- **The Domino draft** (DFlash2) has five sliding-window MLA layers and a small transformer **corrector**.
  - The corrector's **head** picks a pool of candidate tokens from the draft logits.
  - Its **rollout** re-scores the block one slot at a time.

**Parallelism**
- **TP** is tensor parallelism.
- **DCP** is decode context parallelism. Each attention layer's KV cache is split over the DCP ranks by
  token, so at TP8/DCP8 each of 8 ranks holds 1/8 of every request's context. The query heads are gathered
  from all ranks, and the partial results are merged back.
- **PD:** prefill/decode disaggregation. Every measured point ran the megakernel on the decode workers.

**GPU terms**
- **PDL** (programmatic dependent launch): the next kernel launches before the current one ends, and waits
  at a sync point for the data it needs.
- **Multicast / mailbox:**
  - Multicast is an NVLink multicast object over symmetric memory: one store reaches every rank.
  - A mailbox is a slot that a peer writes, with a flag the reader polls. Together they replace NCCL
    collectives at these small sizes.
- **tcgen05:** the Blackwell tensor-core instructions (UMMA with tensor memory).
- **CTA, cluster:** a thread block, and a group of thread blocks that share distributed shared memory.

## Summary

One row per entry, in section order. The PR column links to the PR's section.

| ID | PR | Optimization | Phase | Default | Measured gain | Beyond K3.1 | Numerics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [RND1](#rnd1-compose-the-dflash-round-from-sglangs-bound-phases-including-a-transformer-corrector-draft) | [#141](#141-the-mid-curve-dflash-stack) | Compose the DFlash round from SGLang's bound phases (corrector drafts included) | DFlash round: orchestration | on | -0.09..-0.39 ms at 1-8 requests, ~103k ctx, 7 drafted tokens (alone) | partly | bitwise |
| [RND2](#rnd2-run-the-round-over-sglangs-rank-local-draft-window-ring) | [#141](#141-the-mid-curve-dflash-stack) | Run the round over the rank-local draft window ring | DFlash round: block prep / aux under DCP | on | -0.04..-0.30 ms (combined with SGLang's ring) | partly | reduction order only |
| [RND3](#rnd3-gather-the-input-embedding-from-the-owner-rank-instead-of-all-reducing-it) | [#141](#141-the-mid-curve-dflash-stack) | Gather the input embedding from the owner rank, no all-reduce | target verify / DFlash round: embedding | on | lookup 6.2 vs 38-41 µs; embed stage -3..-6 µs | yes | bitwise |
| [RND4](#rnd4-prepare-the-draft-block-in-one-launch) | [#141](#141-the-mid-curve-dflash-stack) | Prepare the draft block in one launch | DFlash round: block prep | on | round prep -8 µs at 1 request; step within noise (combined) | partly | bitwise |
| [RND5](#rnd5-stage-the-correctors-sampling-parameters-only-when-they-change) | [#141](#141-the-mid-curve-dflash-stack) | Stage corrector sampling params only when they change | Domino draft: sampling setup | on | not measured alone (4 eager ops per round) | yes | bitwise |
| [RND6](#rnd6-plan-the-draft-and-verify-metadata-on-a-highest-priority-stream-beside-the-draft-graph) | [#141](#141-the-mid-curve-dflash-stack) | Plan draft and verify metadata on a highest-priority stream | DFlash round: metadata | on | -0.06..-0.34 ms alone; -0.10..-0.41 ms with RND9 | yes | bitwise |
| [RND7](#rnd7-run-the-top-p-sampled-accept-with-block-verification-in-one-launch) | [#141](#141-the-mid-curve-dflash-stack) | One-launch top-p sampled accept with block verification | DFlash round: accept | on | -0.16..-0.54 ms p50; kernel 41-83 vs 184-341 µs | yes | changes arithmetic (distribution-equivalent) |
| [RND8](#rnd8-decide-the-accept-identically-on-every-rank-with-16-cta-clusters-and-the-commit-in-the-same-launch) | [#141](#141-the-mid-curve-dflash-stack) | Rank-invariant 16-CTA accept, no broadcast, commit in the launch | DFlash round: accept | on | kernel -8 µs; round build -0.05/-0.10 ms at 1 request (combined) | yes | bitwise |
| [RND9](#rnd9-split-the-aux-append-project-beside-the-accept-store-after-it) | [#141](#141-the-mid-curve-dflash-stack) | Split the aux append around the accept | DFlash round: aux append | on | -0.02..-0.19 ms alone (+0.10 ms at 8 requests, 4 drafted tokens); -0.10..-0.41 ms with RND6 | partly | bitwise |
| [RND10](#rnd10-store-the-committed-aux-rows-with-one-kernel) | [#141](#141-the-mid-curve-dflash-stack) | Store committed aux rows with one kernel | DFlash round: aux store | on | -0.08..-0.33 ms; 96 ops to one 3 µs kernel | partly | bitwise |
| [RND11](#rnd11-choose-the-aux-launch-points-store-right-after-the-accept-projection-after-the-sampling-kernel) | [#141](#141-the-mid-curve-dflash-stack) | Aux launch points: early store, projection after the sampling kernel | DFlash round: aux scheduling | on | ~0 (within noise) | partly | bitwise |
| [RND12](#rnd12-pre-warm-one-sampled-round-per-batch-size-at-start-up) | [#141](#141-the-mid-curve-dflash-stack) | Pre-warm one sampled round per batch size at start-up | DFlash round: start-up | on (needs SGLang caller) | first sampled request 4.2-4.6 s to 0.84 s | yes | n/a |
| [DRF1](#drf1-run-the-domino-drafts-decoder-layers-as-one-megakernel-chain) | [#141](#141-the-mid-curve-dflash-stack) | Domino draft layers on the megakernel chain | Domino draft: decoder layers | on | step -0.13..-0.30 ms at 1-8 req (with DRF5); 40 rows -0.44..-0.62 ms vs SGLang layers | partly | changes arithmetic (distribution-equivalent; draft within rel 2^-5) |
| [DRF2](#drf2-size-the-draft-hops-mailboxes-to-the-rows-served-with-one-parity) | [#141](#141-the-mid-curve-dflash-stack) | Hop mailboxes sized to served rows, one parity | Domino draft: decoder layers | on | 147 -> 46 MB per rank; KV pool +0.31 % | yes | bitwise |
| [DRF3](#drf3-fold-the-convs-prepare-side-into-the-conv-projections-split-k-epilogue) | [#141](#141-the-mid-curve-dflash-stack) | Conv prepare folded into the conv projection epilogue | Domino draft: decoder layers | on | -9..-16 µs per round at <= 12 rows (microbench) | partly | bitwise |
| [DRF4](#drf4-write-the-drafts-window-core-into-the-chains-latent-in-place) | [#141](#141-the-mid-curve-dflash-stack) | Window core written into the chain's latent in place | Domino draft: attention core | on | -21..-23 µs per draft round | yes | bitwise |
| [DRF5](#drf5-run-the-whole-draft-as-one-cuda-graph-with-the-correctors-side-work-on-forked-streams) | [#141](#141-the-mid-curve-dflash-stack) | One draft graph, corrector side work on forked streams | Domino draft: graph structure | on | head 152 -> 98 µs at 1 req (with DRF1) | yes | bitwise |
| [DRF6](#drf6-build-the-correctors-candidate-pool-from-per-rank-top-k-and-one-nvlink-multicast-all-gather) | [#141](#141-the-mid-curve-dflash-stack) | Candidate pool via per-rank top-K and one multicast all-gather | Domino draft: corrector head | on | head 147 -> 88 µs (1 req), ~260 -> 88 µs (2-8); with DRF9 step -0.28..-0.57 ms | yes | bitwise except boundary ties |
| [DRF7](#drf7-run-the-pool-heads-lm_head-gemm-as-a-read-once-split-k-gemm) | [#141](#141-the-mid-curve-dflash-stack) | Pool head lm_head GEMM as read-once split-K | Domino draft: corrector head | on | 57 vs 69 µs at 5-8 rows; head -7..-11 µs | yes | reduction order only |
| [DRF8](#drf8-build-the-candidate-pool-in-one-launch-select-multicast-exchange-select) | [#141](#141-the-mid-curve-dflash-stack) | Candidate pool select, exchange and select in one launch | Domino draft: corrector head | on | head -12..-22 µs in engine | yes | bitwise |
| [DRF9](#drf9-run-the-whole-blocks-corrector-rollout-in-one-cluster-launch) | [#141](#141-the-mid-curve-dflash-stack) | Whole-block corrector rollout in one cluster launch | Domino draft: corrector rollout | on | rollout 407 -> 235 µs (4 drafted), 664 -> 379 µs (7) | partly | reduction order only |
| [DRF10](#drf10-hide-the-8-cta-rollouts-phase-latency-and-compute-each-ctas-cross-query-locally) | [#141](#141-the-mid-curve-dflash-stack) | Latency-hidden 8-CTA rollout, local cross query | Domino draft: corrector rollout | on | kernel -22..-25 % (bitwise) | yes | bitwise |
| [DRF11](#drf11-run-the-rollout-on-one-16-cta-cluster-per-request-with-weights-streamed-through-a-shared-memory-ring) | [#141](#141-the-mid-curve-dflash-stack) | 16-CTA rollout with a TMA weight ring and mbarrier exchanges | Domino draft: corrector rollout | on | kernel -57..-107 µs per round; -0.07 ms per step at 3-6 req | partly | reduction order only |
| [DRF12](#drf12-trim-the-16-cta-rollouts-per-slot-and-slot-0-latency) | [#141](#141-the-mid-curve-dflash-stack) | 16-CTA rollout: one exchange fewer, slot 0 without stalls | Domino draft: corrector rollout | on | -15.6..-17.8 µs per round (kernel) | partly | bitwise |
| [IDX1](#idx1-fold-the-indexers-wk-and-weights_proj-into-the-verifys-mla-projection) | [#141](#141-the-mid-curve-dflash-stack) | Fold wk / weights_proj into the verify MLA projection | target verify: MLA projection | on | ~0 alone; enables IDX2, IDX3, IDX6 | yes | bitwise for qkv-a and gate; reduction order only for the index key and head gate |
| [IDX2](#idx2-fusedindexfront-the-index-k-store-and-the-index-query-in-one-kernel-1-16-rows) | [#141](#141-the-mid-curve-dflash-stack) | FusedIndexFront: index-K store + index query in one kernel (1-16 rows) | target verify: MLA DSA index front | on | -0.06..-0.20 ms/step at 1-2 requests (with IDX1) | partly | reduction order only |
| [IDX3](#idx3-smallindexfront-a-64-cta-index-front-with-a-tma-weight-ring-17-32-rows) | [#141](#141-the-mid-curve-dflash-stack) | SmallIndexFront: 64-CTA front with a TMA weight ring (17-32 rows) | target verify: MLA DSA index front | on | -0.18 ms at 24 rows; +0.05 ms at 18 rows | partly | reduction order only |
| [IDX4](#idx4-run-the-index-front-first-on-the-main-stream-and-fork-the-mla-query-after-the-score-17-32-rows) | [#141](#141-the-mid-curve-dflash-stack) | Front first on main, MLA query forked after the score (17-32 rows) | target verify: MLA stream schedule | on (DCP > 1) | -0.24 / -0.35 ms at 18 / 24 rows (with IDX3's TMA feed) | yes | bitwise |
| [IDX5](#idx5-tcgen05-indexerscore-deepgemms-fp8-paged-logits-one-query-block-per-request-pdl-pre-wait-staging) | [#141](#141-the-mid-curve-dflash-stack) | tcgen05 IndexerScore with per-request Q block and PDL staging | target verify: MLA DSA index score | on | -1.5..-2.3 µs per MLA layer (bench); not isolated in engine | partly | bitwise |
| [IDX6](#idx6-tp-shard-the-replicated-mla-qkv-a-projection-and-all-gather-the-latent-from-the-gemm-epilogue) | [#141](#141-the-mid-curve-dflash-stack) | TP-shard the MLA qkv-a projection, all-gather the latent from the epilogue | target verify: MLA projection | on (<= 16 rows, DCP = TP) | -0.12..-0.13 ms/step at 1 request | yes | bitwise |
| [IDX7](#idx7-build-the-sparse-verify-step-view-in-one-launch) | [#141](#141-the-mid-curve-dflash-stack) | Sparse-verify step view in one launch | target verify: step prep | on | 26 -> 2 µs per verify; step gain within noise | partly | bitwise |
| [IDX8](#idx8-cpasync-warp-split-k-for-the-8-row-or-smaller-verify-projections-tried-not-adopted) | [#141](#141-the-mid-curve-dflash-stack) | cp.async warp split-K projections (tried, not adopted) | target verify: MLA / KDA projections | off | +0.06..+0.23 ms/step (regression) | no | changes arithmetic |
| [DCP1](#dcp1-select-the-dcp-top-k-with-one-local-push-and-one-early-exact-merge) | [#141](#141-the-mid-curve-dflash-stack) | DCP top-k as one local push and one early exact merge | target verify: MLA layers (DSA top-k) | on | selection 21.9-24.6 -> 15.1-16.2 µs/layer; -0.13..-0.53 ms step p50 alone (TP8/DCP8) | yes | reduction order only |
| [DCP2](#dcp2-exchange-the-query-and-the-head-partials-through-nvlink-mailboxes-instead-of-collectives) | [#141](#141-the-mid-curve-dflash-stack) | Query and head partials through NVLink mailboxes | target verify: MLA layers (DCP exchange) | on | -0.10..-0.32 ms step p50 over DCP1; with DCP1 -0.28/-0.46 ms at 1/4 requests | yes | bitwise |
| [DCP3](#dcp3-size-trtllm-gens-kv-split-from-the-ranks-share-of-the-top-k) | [#141](#141-the-mid-curve-dflash-stack) | trtllm-gen KV split sized from the rank's top-k share | target verify: MLA layers (sparse core fallback) | on (fallback only after DCP4) | stage -99/-157 µs per step; -0.09..-0.21 ms step p50 (one job) | yes | changes arithmetic (tolerance-equal) |
| [DCP4](#dcp4-run-the-dcp-sparse-attention-as-a-tensor-core-decode-that-pushes-its-rows-to-the-head-owners) | [#141](#141-the-mid-curve-dflash-stack) | Pushing tensor-core sparse decode (TcsDecode / TcsDecodePair) | target verify: MLA layers (sparse core) | on | stage 20.4/26.7 -> 16.5/22.2 µs/layer; -0.21..-0.38 ms step p50 with DCP3+DCP5 | partly | changes arithmetic (tolerance-equal) |
| [DCP5](#dcp5-spread-the-pushed-dcp-merge-over-more-ctas-and-release-the-o-proj-early-per-verify-width) | [#141](#141-the-mid-curve-dflash-stack) | Pushed merge rows per CTA and early o-proj trigger per width | target verify: MLA layers (DCP merge) | on | -1.0..-3.4 µs/layer in microbench; no resolved step gain | partly | bitwise |
| [KDA1](#kda1-keep-the-kda-replayssm-records-in-fp32-through-the-verify-and-the-commit) | [#141](#141-the-mid-curve-dflash-stack) | FP32 ReplaySSM records in the KDA verify and commit | target verify: KDA layers / DFlash round: KDA commit | on | no cost vs BF16 records (within ±0.3% step); lets the MK verify run with FP32 records | yes | bitwise |
| [KDA2](#kda2-build-every-row-sized-resource-for-one-64-row-verify-envelope) | [#141](#141-the-mid-curve-dflash-stack) | 64-row verify envelope (requests = floor(64 / rows per request)) | target verify: all layers | on | 9-12 requests at 5 rows: 20.7-23.3 ms vs 324-344 ms eager stock | yes | bitwise |
| [KDA3](#kda3-split-each-kda-head-over-4-ctas-instead-of-8-once-the-grid-outgrows-one-wave) | [#141](#141-the-mid-curve-dflash-stack) | 4 CTAs per KDA head once the grid outgrows one wave | target verify: KDA layers | on | -0.18 / -0.58 ms step at 4 / 8 requests (5 rows) | yes | bitwise |
| [KDA4](#kda4-tune-the-kda-schedule-table-behind-its-real-neighbours-over-bitwise-equal-schedules-only) | [#141](#141-the-mid-curve-dflash-stack) | KDA schedule table tuned in the PDL chain, bitwise candidates only | target verify: KDA layers | on | 0.6-3.0 µs per KDA layer at re-tiled widths; not measured alone in serving | partly | bitwise |
| [KDA5](#kda5-let-each-cta-prepare-only-its-own-tokens-q-and-k-also-when-a-block-has-fewer-tokens-than-the-cluster-has-ctas) | [#141](#141-the-mid-curve-dflash-stack) | Token-owned q/k prologue with fewer tokens than CTAs | target verify: KDA layers | on | 0.3-0.5 µs per KDA layer at 1-2 requests (6 rows) | partly | bitwise |
| [KDA6](#kda6-hand-the-o-projection-consumers-mailbox-re-arm-and-fence-to-an-idle-warp-group) | [#141](#141-the-mid-curve-dflash-stack) | O-projection consumer's re-arm and fence handed to an idle warp group | target verify: o-projection all-reduce consumer | on | -0.03 to -0.15 ms step at 1-2 requests | yes | bitwise |
| [KDA7](#kda7-release-the-next-layers-attnres-at-the-moe-tails-entry-from-5-rows) | [#141](#141-the-mid-curve-dflash-stack) | Next AttnRes released at the MoE tail's entry from 5 rows | target verify: MoE tail to next layer | on | -0.12 ms (5 rows) / -0.08 ms (8 rows) at 1 request | partly | bitwise |
| [KDA8](#kda8-fold-the-kda-commit-with-one-transposed-warp-reduction-per-step) | [#141](#141-the-mid-curve-dflash-stack) | KDA commit fold with one transposed warp reduction per step | DFlash round: KDA commit | on | kernel 10-12% faster; step within noise alone | yes | bitwise |
| [KDA9](#kda9-let-the-commit-launch-also-write-the-rounds-committed-lengths) | [#141](#141-the-mid-curve-dflash-stack) | KDA commit launch writes the committed lengths | DFlash round: KDA commit | on | 3 dependent launches (14.8 µs) removed; step within noise alone | yes | bitwise |
| [MOE1](#moe1-launch-the-routed-experts-at-the-routing-kernels-entry) | [#141](#141-the-mid-curve-dflash-stack) | Routed experts launched at the routing kernel's entry | target verify: MoE routing -> experts | on | 20 rows -0.04 ms (one job), -0.10 pooled; 32 rows -0.23..-0.32 ms | yes | bitwise |
| [MOE2](#moe2-run-the-tp8-routed-experts-on-claimed-work-lists-bitwise-to-the-static-split) | [#141](#141-the-mid-curve-dflash-stack) | Claimed work-list routed experts, bitwise to the static split | target verify: MoE routed experts | on | -0.30..-0.88 ms per step (1-8 requests) | partly | bitwise |
| [MOE3](#moe3-size-the-shared-experts-down-projection-so-it-ends-inside-the-routed-experts) | [#141](#141-the-mid-curve-dflash-stack) | SharedDown SMs sized to end inside the routed experts | target verify: MoE shared expert | on | -0.18 ms at 10 rows; ~-0.2..-0.3 ms at 20-24 rows | partly | bitwise |
| [MOE4](#moe4-run-the-split-k-shared-expert-on-an-urgent-stream-and-let-the-moe-tail-poll-its-rows-instead-of-joining) | [#141](#141-the-mid-curve-dflash-stack) | Split-K shared expert on an urgent stream, tail polls instead of joining | target verify: MoE shared expert -> tail | on | -0.21..-0.27 ms at 5 rows, -0.12 ms at 8 rows | yes | bitwise |
| [MOE5](#moe5-copy-the-routing-kernels-mxfp8-plan-into-the-5-7-row-routed-experts) | [#141](#141-the-mid-curve-dflash-stack) | Routing plan copied into the 5-7-row experts | target verify: MoE activation quantization | on (A/B switch) | neutral on GB300; -1.3% on VR200 (sgl-project/sgl-nvidia-mega#99) | partly | bitwise |
| [MOE6](#moe6-prefetch-the-next-weights-into-l2-from-the-routed-experts-drain-experts-ahead) | [#141](#141-the-mid-curve-dflash-stack) | Experts L2-prefetch the next weights in their drain | target verify: MoE experts -> tail / next projection | on | -0.15..-0.17 ms at 6/8 rows; ~-0.2 ms at 12 rows (combined) | yes | bitwise |

## Adding a PR's optimizations

A PR that adds or changes K3.1 optimizations adds its own section to this doc. The repository's
[`opt-catalog`](../../.agents/skills/opt-catalog/SKILL.md) agent skill does most of the work.

1. **Append a `## #<N>: <title>` section** at the end of the doc, with the same parts as the sections above.
   A PR with one or two techniques may fold its reuse guidance and dependencies into the entries.
2. **Number new entries** after the highest ID of their prefix in the doc. Use the entry format of the
   sections above.
3. **Append one summary row** per new entry, with the PR in the PR column.
4. **When the PR changes or replaces an earlier entry's technique,** describe the change in a new entry.
   Then:
   - add a row to the earlier entry's metadata table: `| Changed by | MOE7 (#<N>): <what changed> |`;
   - add "(changed by MOE7)" to the earlier entry's summary row;
   - leave the rest of the earlier entry as it is. Fix it in place only to correct a mistake.
5. **State the scope:** what the PR serves, what its entries describe, and how its numbers were measured.
6. **Check the doc** with the skill's `scripts/check_doc.py`. Its `--pr <N>` option checks that section's
   code paths against the PR's head, since earlier sections' paths may have moved since.

## #141: The mid-curve DFlash stack

### Scope and results

[sgl-project/sgl-nvidia-mega#141](https://github.com/sgl-project/sgl-nvidia-mega/pull/141) adds these
optimizations. The stack runs the DFlash2 "Domino" speculative decode of Kimi-K3.1-Pro FP4 on GB300 at
TP8/DCP8 and TP16/DCP16, with 1 to 12 requests on a decode worker. That is the middle of the AgentX curve:
16 to 104 concurrent users at 200 to 465 tok/s/user. The PR squashes about 100 commits and builds on
sgl-project/sgl-nvidia-mega#87.

End to end, Dynamo + SGLang prefill/decode disaggregation with this stack as the decode (the v16 build)
reached the following, at P90 tok/s/user and total tok/s per GPU, on GB300 NVL72 with 5 drafted tokens and
synthetic acceptance (see below):
- 334.9 tok/s/user and 6,675 tok/s/GPU at 44 users (1 prefill + 5 decode workers, 48 GPUs);
- 310.1 and 7,899 at 64 users (1P7D, 64 GPUs);
- 210.8 and 12,889 at 96 users (1P5D, 48 GPUs).

**How the numbers were measured.**
- **Setup.** Measured on GB300 NVL72 with Kimi-K3.1-Pro FP4, served by Dynamo + SGLang with the megakernel
  decode, during the campaign that built the stack.
- **Builds.** The campaign's own builds of the stack (v12 to v16), from before #141 was ported to mega
  `main` and megakernel API v4. The port has not been re-measured.
- **Step-time A/Bs** alternate the two builds on the same node (ABBA), usually with forced acceptance
  (SGLang's `SGLANG_SIMULATE_ACC_LEN`: an average accept length of 4.014 with 7 drafted tokens and 3.681
  with 5), so both builds run the same rounds.
- **Accuracy.** Every end-to-end point passed the campaign's GSM8K gate (0.978 to 0.982 against a 0.9
  threshold).
- **Trace rows** name the campaign group of the original commits ("M01" to "M37", or "S" items for code
  that started in SGLang) and those commits. The commits are on the `k31pro-agentx/consolidated` branch of
  sgl-nvidia-mega, or of sglang for the commits marked "SGLang".

### Picking optimizations to reuse

**Building blocks.** Most entries are one of a few patterns. The patterns carry to other models
more easily than the kernels do.
- **Cross-rank exchange without collectives** (NVLink multicast stores into Lamport mailboxes, polled by
  the reader):
  - DCP1 (top-k selection), DCP2 (query and partials), DCP4 (push from the epilogue);
  - IDX6 (latent all-gather from a GEMM epilogue);
  - DRF6 and DRF8 (distributed top-K); RND3 (peer reads instead of an all-reduce);
  - KDA6 and DRF2 (cheaper re-arm, right-sized mailboxes).

  They need one NVLink domain with multicast. A slow peer stalls every rank until a deadline (fail-stop).
- **Fewer launches.** One kernel for a chain of small ops:
  - IDX2, IDX3, IDX7; RND4, RND7, RND8, RND10; KDA9;
  - DRF1, DRF3, DRF4, DRF9.

  These pay most at 1-4 requests, where the step is latency-bound.
- **Overlap and launch order** (PDL, stream priority, side streams): MOE1, MOE4, KDA7, IDX4, DCP5, DRF5,
  RND6, RND9, RND11. These are usually bitwise and cheap to try. They depend on the neighbors' grid sizes,
  so re-check them when a neighbor kernel changes.
- **Load balance and SM budgeting:**
  - MOE2 (claimed work lists that stay bitwise);
  - MOE3 (side-kernel SMs sized to end inside the main kernel);
  - KDA3 (CTAs per head sized to one wave);
  - DRF11 (one 16-CTA cluster per request).
- **Fewer bytes:**
  - IDX6 (shard a replicated projection);
  - MOE6 (prefetch the next weights into L2 during an HBM-idle drain);
  - DRF7 (read the weight once);
  - IDX5 (stream the index keys once per request).
- **How to tune:** KDA4 (time candidates inside the real PDL chain and keep only bitwise-equal ones) and
  KDA2 (derive every row-sized buffer from one envelope constant).
- **Rank agreement without communication:** RND8 (every rank computes the same accept) and MOE2 (a dynamic
  schedule pinned to a static summation order).

**Applicability matrix.** Each cell says how far the entry goes beyond what was measured: K3.1 at TP8/DCP8
on GB300 with 5, 6 or 8 verify rows per request. In the cells:
- "any" means the code has no limit there;
- a range is the code's limit;
- "tuned" means the code runs but its tables were swept only for the measured setup.

The last column names the first thing to change to generalize the entry.

| Entry | Rows / requests | TP / DCP | GPUs | Other models | First change to generalize |
| --- | --- | --- | --- | --- | --- |
| RND1 | the verify graph's sizes | any | any | pattern yes; phases per model | per-model verify and commit phases plus an SGLang binding module |
| RND2 | any | DCP > 1 only | any | sliding-window drafts | none in this package (the ring is SGLang's) |
| RND3 | up to 1,024 ids | TP >= 2 in one NVLink domain | peer access + symmetric memory | any vocab-parallel embedding | free the stock shard; move to SGLang |
| RND4 | any | TP >= 2 | any (Triton) | DFlash-style drafts | ring locations in the kernel; build at load |
| RND5 | any | any | any | any graph-captured sampler | move into SGLang's sampler with a change flag |
| RND6 | any | any | any | verify metadata independent of drafted tokens | SGLang private graph inputs for the draft runner |
| RND7 | blocks of 2-32 tokens, up to 256 rows | any | SM100 / SM103 (clusters) | any top-p sampled accept | top-k and min-p in the threshold pass |
| RND8 | 16-CTA clusters while they fit one wave | any, with rank-identical inputs | as RND7 | any replicated accept | periodic cross-rank check; re-tune the cluster cap |
| RND9 | any (largest at small batches) | any | any | drafts fed by target hidden states | none in this package (the split is SGLang's) |
| RND10 | any | any (DCP owner rule) | any (Triton) | drafts with FP8 MLA KV | paged layouts; move into SGLang |
| RND11 | any | any | any | lesson only | drop both switches unless re-measured |
| RND12 | every batch size | any | any | any lazily built round | compile at build; an SGLang caller |
| DRF1 | up to 40 rows (TP8) | TP8, TP16; rank-local draft window | GB300 | this draft's layer stack | one-pass producer for 64 rows |
| DRF2 | any | any | any | any Lamport mailbox in a graph | none |
| DRF3 | up to 12 rows | TP8 (TP16 path untested) | any | DFlash2 conv drafts | spread the epilogue over more warps |
| DRF4 | any | rank-local draft attention | trtllm-gen MLA backend | sliding-window MLA drafts | a general "out, no LSE" backend option |
| DRF5 | any | any | any | any graph with independent tail inputs | SGLang's `corrector_sampler` builder binding |
| DRF6 | any | TP >= 2 with multicast | multicast | any top-K over sharded logits | superseded by DRF8 |
| DRF7 | up to 40 rows | any | tuned (GB300) | any small-M weight-bound GEMM | more N tiles or a 2-CTA MMA past 40 rows |
| DRF8 | up to 40 rows, 1-15 slots | TP >= 2 with multicast | multicast | any distributed top-K | a fallback without multicast |
| DRF9 | requests x 8 CTAs in one wave | any | clusters | small autoregressive heads | occupancy query; parameterized lane maps |
| DRF10 | as DRF9 | any | clusters | patterns general | none |
| DRF11 | 1-7 requests | any | GB300 (16-CTA clusters, ~216 KB shared memory) | 2-layer width-256 corrector, pool 2048 | a lower-shared-memory variant for 8-14 requests |
| DRF12 | as DRF11 | any | as DRF11 | patterns general | none |
| IDX1 | any | any | any | DSA models (DeepSeek-V3.2-style) | one packed layout shared with SGLang |
| IDX2 | 1-16 rows | any TP, any DCP | tuned (GB300) | NoPE indexers, 32 x 128 heads | head and dim parameters; RoPE and Hadamard |
| IDX3 | 17-32 rows | any | TMA | as IDX2 | a row split for 33-64 rows |
| IDX4 | 17-32 rows | DCP > 1 | any | MLA + DSA | an occupancy rule instead of a row table |
| IDX5 | up to 8 rows per request | any | SM100 family | DSA indexers, heads x rows <= 256 | upstream the changes into DeepGEMM |
| IDX6 | up to 16 rows | DCP = TP > 1 today (TP >= 2 in principle); multicast | multicast | MLA models that replicate q_a / kv_a | decouple from the DCP mailbox |
| IDX7 | up to 16 rows per request | any | any (Triton) | lesson general | a mirror digest and a unit test |
| IDX8 | not adopted | | | | |
| DCP1 | any up to the build's rows | DCP 8 or 16, any TP | multicast | DSA with token-interleaved DCP, top-2048 | warp-to-rank map and candidate count for other DCP |
| DCP2 | up to 64 rows | DCP = TP, one NVLink domain | multicast | MLA with DCP x heads <= 128 | a head-to-owner map for DCP < TP |
| DCP3 | any | any DCP > 1 | trtllm-gen | any DSA on trtllm-gen | none (applies to SGLang's stock call too) |
| DCP4 | up to 76 rows (one wave) | DCP x heads = 96 | tcgen05 (SM100 / SM103) | 96 gathered heads only | head count as a layout parameter |
| DCP5 | the table's widths | TP8 table, TP16 rule | tuned (GB300) | method only | a load-time sweep |
| KDA1 | any | any | any | KDA / GDN with ReplaySSM | more than 8 commit steps |
| KDA2 | up to 64 rows | any | any | any megakernel verify | a 128-row tier (experts, tail, mailboxes) |
| KDA3 | by grid size vs SMs | TP8 tuned; TP16 unswept | tuned (GB300) | cluster-split delta rule (K3, GDN) | a one-wave rule instead of the table |
| KDA4 | per width | TP8 | tuned (GB300) | method general | a chain-sweep script that regenerates the table |
| KDA5 | up to 8 rows per request on 8 CTAs | TP8 | clusters | linear attention with a per-token prologue | CTA c owns tokens c, c + C, ... |
| KDA6 | one-shot widths (32 rows TP8, 16 TP16) | TP8, TP16 | any | any Lamport consumer (K3, Qwen3.5) | an idle thread for two-shot consumers |
| KDA7 | published-tail widths | TP8 (TP16 already) | any PDL GPU | any PDL chain | the front-mode tail |
| KDA8 | any | any | any | GDN fold; any multi-dot warp reduction | none |
| KDA9 | any | any | any | any round | none |
| MOE1 | 9-40 rows (loses at 5-8) | TP8; TP16 unmeasured | any PDL GPU | persistent MoE behind a short producer | a rule instead of a table |
| MOE2 | 4-64 rows | TP8 only | tuned (GB300 shared memory) | MXFP4 MoE on this engine; method general | FC2 tile pairs at TP16 |
| MOE3 | per width | TP8 | tuned (GB300) | MoE with a shared expert beside persistent experts | a build-time cost model |
| MOE4 | 5-8 rows | TP8; TP16 unmeasured | any | any polled side-stream consumer | measure TP16 and plain decode |
| MOE5 | 5-7 rows | TP8 (TP16 measured worse) | per architecture (VR200 gains) | MoEs that quantize per CTA | a per-architecture decision |
| MOE6 | the table's widths (6-30 rows) | TP8; TP16 off | bulk L2 prefetch | memory-bound persistent kernels | every width, cap from drain time |

**Where to start for a new model or shape:**
- **Almost anywhere:** RND3, RND6, RND7 / RND8, RND10, RND12, KDA6, KDA8, KDA9, DRF2, DRF5, DCP3 and MOE6.
  They have few shape limits and no model-specific arithmetic.
- **Other DSA + MLA models:**
  - IDX1, IDX5, IDX6, DCP1 and DCP2 carry over with parameter changes.
  - DCP4, IDX2 and IDX3 hard-code K3.1's head counts and need layout work.
- **Other linear-attention (GDN) models:** KDA1, KDA3, KDA5 and KDA8 carry over.
- **Wider batches (more than 64 rows, or 8-row blocks past 8 requests):** start from KDA2's list of what
  stops at 64 rows.
- **Draft entries DRF1, DRF3 and DRF9-DRF12** are written for the DFlash2-Preview-v2 Domino draft's
  shapes. Their patterns carry over; their kernels do not.

### Dependencies between entries

**SGLang changes the entries need.** Where an SGLang hook is missing, the megakernel declines that piece
and SGLang's own path runs.
- **sgl-project/sglang#54680** (the K3.1 DCP > 1 runtime bindings and hooks): IDX1, IDX7, RND2, RND3,
  RND4, RND6, RND9, RND10 and DRF4. RND12's pre-warm call is only documented there; no SGLang PR calls
  it yet.
- **sgl-project/sglang#54674** (the rank-local draft window ring): RND2, and the megakernel draft attention
  in DRF1.
- **sgl-project/sglang#54648** (ReplaySSM records in the SSM state dtype): KDA1's FP32 records. Until it
  lands, SGLang allocates BF16 records.
- **sgl-project/sglang#52165** (the transformer corrector, merged): RND1, DRF6 and DRF9.
- **Not yet in any SGLang PR.** Both existed only in the campaign's SGLang. Without them, today's SGLang
  keeps the corrector draft on its own round.
  - Lifting the default corrector guard in `bind_dflash_runtime` (RND1).
  - The `corrector_sampler` builder binding (DRF5-DRF12).

**Chains inside the doc** (A -> B: B needs A):
- **Round:**
  - RND1 -> every other RND entry;
  - RND3 -> RND4; RND7 -> RND8; RND9 -> RND10 -> RND11;
  - RND7, RND9 and RND10 -> RND12.
- **Draft:**
  - DRF1 -> DRF2, DRF3, DRF4;
  - DRF6 -> DRF7 -> DRF8;
  - DRF9 -> DRF10 -> DRF11 -> DRF12;
  - DRF5 ties the layers (DRF1), the head (DRF6) and the rollout (DRF9) into one graph.
- **Indexer:**
  - IDX1 -> IDX2, IDX3, IDX6; IDX3 -> IDX4;
  - IDX2, IDX4 and IDX6 read the DCP q mailbox of DCP2.
- **DCP:** DCP2 -> DCP4 -> DCP5. DCP1 is independent. DCP3 is the fallback core where DCP4 does not
  serve.
- **KDA:**
  - KDA1 -> KDA3, KDA5, KDA8; KDA8 -> KDA9;
  - KDA4 holds the schedule tables that KDA2's new widths and KDA5's switch live in.
- **MoE:** MOE2 -> MOE3 and MOE6. MOE1's warm pass hides MOE2's in-kernel grouping.

**Interactions to watch when changing one entry:**
- **The aux GEMM and the accept.** RND9's aux projection GEMM ran beside the top-p accept and slowed it
  2x (RND8). RND11 moved its launch point. RND8's 8-row cluster cap was tuned before that move.
- **Index front vs MLA query.** IDX2's front cannot share SMs with the MLA query. IDX4's stream order
  exists because of that, and both depend on those kernels' register and shared-memory sizes.
- **Re-sweeps after a speed-up.**
  - MOE3's SharedDown SM counts depend on how fast the routed experts run. They needed a re-sweep after
    MOE2 and will need one after any expert speed-up.
  - KDA4's tables depend on the in-projection GEMM and its release point. sgl-project/sgl-nvidia-mega#107
    would make them stale.
- **IDX6 and MOE6.** IDX6 shards the projection that MOE6 prefetches, so MOE6's prefetch now points at
  each rank's own rows.
- **Multicast memory.** It is taken before the KV cache is sized. DCP1, DCP2, IDX6, DRF1 and DRF8 all
  use it. DRF8 has no fallback without multicast; a binding failure fails the start-up.

### The DFlash round: orchestration, embedding, accept, aux append and start-up

#### RND1. Compose the DFlash round from SGLang's bound phases, including a transformer-corrector draft

| | |
| --- | --- |
| Phase | DFlash round: orchestration (draft, verify, accept, KDA commit, aux append) |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime.decode_round`, `_round`, `_unserved`, `draft_sampler`, `DFLASH_BINDINGS`, `DFLASH_CORRECTOR_BINDINGS`) |
| Default | on; switch: none (`draft_sampler` picks each phase from what the build and SGLang's bindings offer) |
| Numerics | bitwise against the same phases in SGLang's round (the runtime only orders them; the MK KDA commit folds into the same FP32 state) |
| Served shapes | every batch size the megakernel verify graph covers; greedy and sampled batches; selector or transformer-corrector drafts; TP8/DCP8 and TP16/DCP16 on GB300. Measured at TP8/DCP8 |
| Depends on | sgl-project/sglang#52165 (the corrector); an SGLang binding that lifts its default corrector guard (see Constraints) |
| Trace | ARIA group M02 (H01 runtime); original commits `458979bc47` |

**What it does.** SGLang's DFlash worker hands the runtime the whole decode round through one entry point, `decode_round`. The runtime does not copy SGLang's phases: it binds them by name (`DFLASH_BINDINGS`, plus optional groups for the corrector, the draft KV ring, the window ring and the split aux) and calls them. It runs a phase on the megakernel only where the build offers one. `draft_sampler` picks each phase before the draft graph captures and logs the choice once. Each round runs block prep, the draft graph, the MK verify, the accept, the KDA commit, the publish of the new lengths and the aux append. A round it cannot serve returns `None` before any launch, and SGLang runs its own round; rank 0 logs the reason once. Such rounds are a batch size outside the graphs, grammar, logprobs, adjusted logits, no decode graph under MLP sync, or a sampled batch whose draft proposes no q. M02 extended this to the Domino draft with a transformer corrector. The runtime binds SGLang's corrector and its context window, starts a PD decode request's window at its first decode position, and lets SGLang's aux write the committed rows into that window.

**Why it helps.** Before M02, SGLang's corrector guard declined the runtime for a corrector draft, so only the verify ran on the megakernel. Composing the round lets the MK KDA commit and the later round levers (RND3 to RND12) run for the draft that is actually served. The first gain came from the MK KDA commit alone: under SGLang's default `SGLANG_SPEC_TP_SYNC=init` there was no accept broadcast to replace.

**Constraints and drawbacks.**
- Every phase is still issued from Python every round. In the campaign's per-phase comparison (5 drafted tokens), host and launch time (prep, embedding, post-processing, idle) was 118 / 119 / 124 µs per step for this stack against 39 / 43 / 45 µs for vLLM at 1 / 2 / 4 requests.
- It reads SGLang by name. An SGLang refactor breaks it until the bindings and the contract test are updated.
- SGLang `main`'s `bind_dflash_runtime` still applies a default corrector guard, and sgl-project/sglang#54680 as posted does not lift it. With `DFLASH_GUARDS = {}`, today's SGLang `main` declines the runtime for a corrector draft. The campaign's SGLang carried the lift.
- Every hand-back condition must be host state that all ranks share. A rank-local condition would desynchronize the collectives.

**Applicability.**
- Problem sizes and concurrency: any block and batch size the verify graph covers; other sizes hand back.
- Parallel configs: any TP, with or without DCP.
- Other models: the pattern (bind whole phases by name, pick per phase, hand back before any launch) is model-independent; the verify and KDA commit phases are K3.1's.
- To generalize: another model needs its own verify and commit phases and an SGLang binding module; another draft type needs its binding group.

**Measured gain.** GB300, TP8/DCP8, 8 verify rows per request (7 drafted tokens), forced acceptance (`SGLANG_SIMULATE_ACC_LEN`, AL 4.014), measured alone. At ~103k-token context: -0.09 / -0.26 / -0.39 ms per step at 1 / 4 / 8 requests. At ~10k context: +0.03 / 0.00 / -0.05 ms. With 4 drafted tokens it was within ±1%. Greedy probes were token-identical (12/12), and GSM8K-50 scored 50/50.

**Alternatives.**
- SGLang's own round (`dflash_worker_v2.py`), optionally with its round graphs (sgl-project/sglang#54666, opt-in). Those replay the accept, KDA commit and aux from per-batch-size graphs: 189 to 62 eager launches, -0.25 ms at 1 request. No plugin coupling, but no MK commit, sampled accept or rank-invariant decision.
- Mega `main`'s runtime (sgl-project/sgl-nvidia-mega#87, sgl-project/sgl-nvidia-mega#114, sgl-project/sgl-nvidia-mega#160). It reads SGLang through round methods (`bind_verify`, `greedy_accept`, `commit_block`), runs the aux in one piece after the commit, has no plan stream, and leaves corrector drafts on SGLang's round. Simpler, with fewer levers.
- One CUDA graph for the whole round. This removes the host gap. But the hand-backs, the window-ring fill for new requests (a DCP collective) and per-round metadata are host decisions today.

**Is this the best approach?** Yes as the structure: binding whole phases keeps SGLang readable and lets each phase move to the megakernel on its own. But per-round Python costs about 80 µs per step against vLLM. The next step is to capture more of the round per batch size (block prep, metadata, accept, commit) in graphs, which this structure allows. The corrector-guard lift must land in SGLang for this entry to apply on `main`.

#### RND2. Run the round over SGLang's rank-local draft window ring

| | |
| --- | --- |
| Phase | DFlash round: draft block prep and aux append under DCP |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`DFLASH_WINDOW_RING_BINDINGS`, `K31DFlashRuntime._prepare_block`, `_append_aux`, `_store_split_aux`) |
| Default | on wherever SGLang binds the ring (SGLang's `SGLANG_OPT_DFLASH_DRAFT_WINDOW_RING`, default on in sgl-project/sglang#54680); switch: none in this package |
| Numerics | reduction order only: the ring holds the pool's FP8 rows bit for bit; the draft's rank-local attention changes only its reduction order |
| Served shapes | sliding-window MLA drafts under DCP (DFlash2-Preview-v2: 5 layers, window 1,024); every served batch size. Measured at TP8/DCP8 |
| Depends on | RND1; sgl-project/sglang#54674 (window ring), sgl-project/sglang#54680 (its binding) |
| Trace | ARIA group M04 (v6mk ring runtime); original commits `74008dbb08` |

**What it does.** Under DCP the draft's KV pool is sharded like the target's. A draft attention over it then needs a query all-gather and an LSE combine in every layer. SGLang's window ring keeps each request's last window (1,024 rows) on every rank, next to the sharded pool, so the draft attends rank-locally. The runtime binds `draft_window_ring` and does what SGLang's round does:
- A request slot's first round fills its window from the pool (`fill_new_requests`, one DCP all-gather, after joining SGLang's pending aux).
- The draft forward writes the block at the ring's `block_locs`.
- SGLang's aux writes the committed rows to the pool and, at the same block locations, to the ring.

The MK aux writes no ring rows, so it stays off when a ring is bound.

**Why it helps.** The draft's 5 layers no longer exchange queries and partial results across ranks, so the draft step loses those collectives and their waits.

**Constraints and drawbacks.**
- The ring costs 1,033 rows (7 drafted tokens) or 1,030 rows (4 drafted tokens) per request slot: 0.025-0.070 GB per rank and -0.2% of the KV pool.
- A runtime that composes the round must use the ring's locations for every draft write. The first version handed the draft the pool's locations, which the backend wrote into the much smaller ring pool. That caused an illegal memory access at 8 requests and silent corruption below.
- The first-round fill is a collective decided on the host, so it stays a separate op (RND4 cannot fold it).
- Draft parity is reduction-order only. On short contexts the per-round rel L2 was at most 0.028 and token agreement 98.0%. At ~100k it stayed inside the old path's own boot-to-boot spread.

**Applicability.**
- Problem sizes: any context; the ring size is set by the window, not the context.
- Parallel configs: useful only with DCP > 1.
- Concurrency: one window per request slot.
- Other models: any sliding-window draft under DCP.
- To generalize: nothing in the runtime is K3.1-specific; the ring lives in SGLang. A full-attention draft would need a ring that grows with context, which removes the point.

**Measured gain.** Combined with SGLang's ring (sgl-project/sglang#54674). Matched ABBA against the previous build (GB300, TP8/DCP8, ~100.9k-token prompts, forced acceptance at AL 3.391 / 4.014, 8 samples per arm per cell, p50):
- 4 drafted tokens: -0.11 / -0.04 / -0.16 / -0.17 / -0.30 ms at 1 / 2 / 3 / 4 / 8 requests;
- 7 drafted tokens: -0.12 / -0.26 / -0.08 / -0.08 / -0.30 ms.

19 of 20 per-job deltas were negative. GSM8K scored 297/300 (7 drafted tokens) and 200/200 (4 drafted tokens).

**Alternatives.**
- DCP draft attention over the sharded pool (SGLang without the ring): no extra memory, but a query all-gather and an LSE combine in every draft layer.
- A replicated draft pool: no collective, but it cost -50% of the KV pool in the campaign.
- Mega `main`'s head-space window cache (sgl-project/sgl-nvidia-mega#116): designed for DCP1 (TP16, one request), not for DCP8.

**Is this the best approach?** Yes for a sliding-window draft under DCP. Its memory is bounded by the window and it removes per-layer collectives. For a full-attention draft, DCP attention over the sharded pool is the better trade.

#### RND3. Gather the input embedding from the owner rank instead of all-reducing it

| | |
| --- | --- |
| Phase | target verify and DFlash round: input embedding (verify tokens and the draft block's noise embedding) |
| Code | `sgl_nvidia_mega/kimi_k31/peer_embedding.py` (`PeerEmbeddingTable`, `enable_peer_gather`, `peer_gather_refusal`, `_peer_embed_kernel`) |
| Default | on at TP >= 2 where SGLang's verify binding enables it; switch: none in this package (the campaign's SGLang switch was not carried) |
| Numerics | bitwise: the owner rank's row (the stock all-reduce adds zeros to it; only the sign of a zero entry may differ) |
| Served shapes | up to 1,024 ids per lookup (decode, verify and draft blocks; prefill keeps the stock lookup); TP >= 2 in one NVLink domain; an unquantized table in the standard vocab-parallel layout. Measured at TP8 on GB300 |
| Depends on | sgl-project/sglang#54680 (`_enable_peer_embedding` and the `VocabParallelEmbedding._peer_gather` hook) |
| Trace | ARIA group M30 (tier A round L2, SGLang item S24); SGLang commit `71a4b0d51a`, moved into this package in sgl-project/sgl-nvidia-mega#141 |

**What it does.** `VocabParallelEmbedding` shards the table by vocabulary. Each rank looks up the ids in its shard, zeroes the rest, and an all-reduce over the TP group sums the partial rows. `enable_peer_gather` moves each rank's shard into symmetric memory and records every peer's shard address. A lookup is then one Triton kernel: each output row is read straight from the rank that owns it, locally or through the peer's mapped memory. The table is read-only after load, so no flag or barrier orders the reads. An id outside the vocabulary gives a zero row, as the stock mask does.

**Why it helps.** At decode widths the all-reduce is a whole collective (a kernel, a cross-rank wait and a launch gap) for a few rows. The peer read is one kernel with no cross-rank wait. With RND4 and RND8 it cut the decode step's collectives from 6 to 3.

**Constraints and drawbacks.**
- Memory: the stock storage is kept, so addresses taken before the move stay valid. Each rank therefore holds one extra shard: 163,840 x 7,168 x 2 B / 8 ≈ 294 MB per GPU at TP8, about 0.7% of the KV pool. (The module docstring's first paragraph says the old storage is freed; the code and the later text keep it.)
- It refuses TP < 2, an embedding on the attention-TP group, a quantized table, another output dtype, and a non-standard shard layout.
- It needs NVLink peer access and symmetric memory. Enabling it is a collective at load.

**Applicability.**
- Problem sizes: any lookup up to 1,024 ids.
- Parallel configs: any TP >= 2 inside one NVLink domain (on GB300 NVL72, the rack).
- Concurrency: independent of it.
- Other models: any model with a vocab-parallel input embedding. Nothing here is K3.1-specific.
- To generalize: free the stock shard once no early reference to it remains, and move it into SGLang as a general decode option (AGENTS.md puts small general optimizations there).

**Measured gain.** GB300, TP8. One lookup in a graph replay took 6.2 µs, the same as a local full-table gather, against 38-41 µs for the stock lookup plus the NCCL all-reduce. In the engine (nsys, 5 drafted tokens, ~100k context) the embedding stage dropped by 3.2 µs at 1 request and 6.2 µs at 2 requests. The end-to-end step was measured only together with RND4, RND5 and RND8 (see RND8). Greedy single-request outputs were bitwise identical for 5 and 7 drafted tokens.

**Alternatives.**
- The stock lookup plus an all-reduce (NCCL, a custom one-shot all-reduce or NVLS): no extra memory, but a collective and a cross-rank wait per lookup.
- A replicated embedding (`SGLANG_ENABLE_EMBED_REPLICATION`): no collective and no peer reads, but the full table (~2.35 GB per GPU) instead of one extra shard.
- Fusing the gather into its consumer (RND4 does this for the draft block): saves the launch, but still needs this table or a replica.

**Is this the best approach?** Yes for decode widths at TP >= 2 inside an NVLink domain. It is a general optimization and belongs in SGLang, with the extra shard freed. At prefill widths the all-reduce is amortized, so the stock path stays.

#### RND4. Prepare the draft block in one launch

| | |
| --- | --- |
| Phase | DFlash round: draft block prep |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/block_prep.py` (`prepare_dflash_draft_block_embed`, `_dflash_block_prep_kernel`), `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime._prepare_block`, `_fused_block_prep`) |
| Default | on; switch: `SGLANG_NVIDIA_MEGAKERNEL_BLOCK_PREP` (development A/B, to be removed) |
| Numerics | bitwise (the same ids, positions, slots, ring locations and embedding rows as the separate ops) |
| Served shapes | every batch and block size; needs RND3's table, a noise-embedding scale of 1.0, and no draft KV ring or an unpaged one. Measured at TP8/DCP8 on GB300 |
| Depends on | RND3 |
| Trace | ARIA group M30 (tier A round lever L2, SGLang item S25); original commits `0a1b499ed4`; SGLang commit `2e4401bded`, moved into this package in sgl-project/sgl-nvidia-mega#141 |

**What it does.** Before every draft graph replay, `_prepare_block` used to run three or four eager launches:
- SGLang's prepare-block kernel (block ids: the bonus token, then mask ids; positions; the verify's KV slots);
- the block's noise embedding (a masked vocab-parallel lookup and a TP all-reduce);
- with an unpaged draft KV ring, a ring-locations kernel.

One Triton kernel (grid: requests x block x hidden/1,024) now writes all of them. It reads each embedding row from its owner rank through RND3's peer table.

**Why it helps.** Eager launches ahead of the draft graph sit on the critical path: the GPU idles while the host issues them. The kernel removes 2-3 launches and one all-reduce per round.

**Constraints and drawbacks.**
- It runs only where RND3's table exists (TP >= 2), the noise scale is 1.0 and any ring is unpaged. Elsewhere the separate ops run. The log line says which path runs, but not why.
- With the window ring of RND2 (the served Domino setup), the ring fill (a collective) and the ring's block locations stay separate ops.
- It is a Triton JIT kernel. The start-up pre-warm (RND12) does not call `_prepare_block`, so the kernel compiles or loads from cache on the first decode round. That breaks the "built at load" invariant.
- The development switch must go before merge.

**Applicability.**
- Problem sizes: any batch and block size.
- Parallel configs: TP >= 2 for the peer gather; any DCP.
- Concurrency: one program per (request, block slot, 1,024 hidden columns).
- Other models: any DFlash-style draft that embeds its block with the target's embedding.
- To generalize: add the window ring's block locations to the kernel, and build the kernel at load.

**Measured gain.** GB300, TP8/DCP8, 5 drafted tokens, ~100k context. The kernel took 6.2-8.3 µs per graph replay against 8.3-10.3 µs for the separate ops. In the engine (nsys) the round-prep stage moved -8.2 µs at 1 request and +1.2 µs at 2 requests. Its step effect was measured only together with RND3, RND5 and RND8 (see RND8). The combined gain was near zero because the side-stream aux chain, not the main-stream prep, bounded the step.

**Alternatives.**
- The separate ops (SGLang's kernel, the stock embedding, the ring kernel): no new code, but 3-4 launches and an all-reduce.
- Capturing block prep in the draft graph: no host launch at all. But the block's inputs (bonus tokens, slots) come from the previous round's accept, so the graph would need those as static inputs. SGLang's round graphs (sgl-project/sglang#54666) take this route for the round's tail.
- Mega `main` (sgl-project/sgl-nvidia-mega#131, open) writes the verify block in place with a hook at the draft graph's tail, which removes part of the prep instead of fusing it.

**Is this the best approach?** Partly. One launch is better than four, but the measured step gain is lost in noise while the aux chain bounds the step. The better end state is block prep captured with the draft graph, with the ring's locations included and the kernel built at load.

#### RND5. Stage the corrector's sampling parameters only when they change

| | |
| --- | --- |
| Phase | Domino draft: corrector sampling setup (before the draft graph replay) |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/corrector.py` (`MegakernelCorrectorDraftSampler.stage_sampling_params`, `_staging_key`) |
| Default | on; switch: none |
| Numerics | bitwise (the static rows already hold the batch's values when the copy is skipped) |
| Served shapes | every batch size of the megakernel corrector sampler; TP8/DCP8 measured |
| Depends on | RND1; the megakernel corrector sampler (DRF6, DRF9) |
| Trace | ARIA group M30 (tier A round lever L2); original commits `cfaa1ab4b8`, `3fab8ef6e4` |

**What it does.** SGLang's `stage_sampling_params` copies the batch's temperatures and greedy mask into the draft graph's static rows before each replay: a clamp, a compare and two copies, four eager ops every round. The megakernel corrector sampler now keeps a key of the last staging: the batch size, and the identity, data pointer and in-place version counter of the temperature and top-k tensors. It keeps references to those tensors and skips the staging when the key is unchanged.

**Why it helps.** In steady decode the sampling tensors rarely change between rounds. The four ops sat ahead of the draft graph on the main stream, so skipping them shortens the host and launch gap before the draft.

**Constraints and drawbacks.**
- It relies on SGLang replacing or modifying these tensors in ways the key sees: a new tensor, a new data pointer or a PyTorch in-place op (which bumps the version counter). A write through a raw pointer or by an external kernel that skips the version counter would leave stale values. Nothing checks that today.
- Holding references keeps the previous batch's tensors alive until the next staging (a few bytes).

**Applicability.**
- Problem sizes and concurrency: any.
- Parallel configs: any.
- Other models: any graph-captured sampler with static parameter rows (EAGLE, MTP or DFlash drafts).
- To generalize: the same key belongs in SGLang's own `stage_sampling_params`, so every draft sampler benefits.

**Measured gain.** Not measured alone. It was part of one round build together with RND3, RND4 and RND8. Expected: a few µs at most per round, because it removes four small eager ops in the host gap before the draft.

**Alternatives.**
- SGLang's unconditional staging: always correct, four ops per round.
- A batch-change flag set by the scheduler when the batch's sampling parameters change: exact and free, but it needs an SGLang interface.
- Staging inside the draft graph from the batch's own tensors: no host ops, but the graph needs stable input addresses for them.

**Is this the best approach?** It is a cheap, correct-in-practice shortcut. The better place is SGLang's sampler, ideally driven by an explicit change flag from the scheduler instead of tensor identity.

#### RND6. Plan the draft and verify metadata on a highest-priority stream beside the draft graph

| | |
| --- | --- |
| Phase | DFlash round: draft and verify forward metadata |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime._plan_round`, `_prepare_verify`, `plans_verify_beside_draft`, `plans_verify_before_draft_writes`, `_plan_mode`) |
| Default | on; switch: `SGLANG_NVIDIA_MEGAKERNEL_R4D` (development A/B, also `draft` / `verify` / `verify_early` for bisecting; to be removed) |
| Numerics | bitwise (scheduling only) |
| Served shapes | every served batch size; verify planning only where SGLang marks the draft runner `private_graph_inputs`, otherwise only the draft metadata is planned. Measured at TP8/DCP8 on GB300 |
| Depends on | RND1; sgl-project/sglang#54680 (private draft graph inputs) |
| Trace | ARIA group M15 (R4-D); original commits `de2a17c985`, `a14890ae6d`, `3f71222753` |

**What it does.** After the block prep, the runtime switches to a plan stream created at priority -128 (PyTorch maps it to the device's highest priority). On that stream it loads the draft graph's batch, marks its metadata ready and records a `draft_ready` event. It then builds the verify's forward batch and graph inputs (`_prepare_verify`) while the draft graph replays. The draft waits only for `draft_ready`; the verify waits for its planned inputs. Nothing on the plan stream reads the drafted tokens, and no collective runs there. The verify replay copies the drafted tokens again after the draft writes them.

**Why it helps.** The campaign's trace showed 68 eager prep ops per round and 134-154 µs of device idle. About 45 µs of draft metadata ran after the aux join, and about 100 µs of verify metadata ran between the draft and verify graphs. Planning both beside earlier work takes them off the main stream. The highest priority matters: at default priority the ~40 small plan kernels waited behind the draft graph's CTAs and could delay the verify.

**Constraints and drawbacks.**
- SGLang's process-wide graph-input pool gave the draft and verify runners the same storage for inputs of equal width. Planning the verify during the draft replay then overwrote the draft's inputs mid-replay (an illegal memory access in 2 of 2 engines). The fix needs SGLang to give the draft runner private inputs (a little more memory). Without it, only the draft is planned.
- Tensors planned for the previous round are kept until the next plan waits, so the plan stream does not reuse memory still in use.
- Correctness depends on stream ordering that a test checks (`test/unit/test_kimi_k31_round_levers.py`), not on a graph.

**Applicability.**
- Problem sizes and concurrency: any; the metadata work grows with batch size.
- Parallel configs: any; no collective runs on the plan stream.
- Other models: any speculative round whose verify metadata does not depend on the drafted tokens.
- To generalize: SGLang's private-input flag must exist for the draft runner of that model.

**Measured gain.** Per-lever toggle in the same engine. GB300, TP8/DCP8, ~100.9k-token prompts, forced acceptance (AL 3.391 / 4.014), p50, noise ±0.1-0.2 ms. This change alone saved:
- 7 drafted tokens: 0.34 / 0.15 / 0.20 / 0.19 / 0.06 ms at 1 / 2 / 3 / 4 / 8 requests;
- 4 drafted tokens: 0.11 / 0.13 / 0.09 / 0.21 / 0.19 ms.

Combined with RND9: 0.29 / 0.39 / 0.41 / 0.18 / 0.10 ms (7 drafted tokens) and 0.21 / 0.19 / 0.12 / 0.14 / 0.16 ms (4 drafted tokens). GSM8K: 297/300 and 197/200.

**Alternatives.**
- Eager metadata on the main stream (SGLang's round): simple, but serial with the graphs.
- Metadata captured in the graphs or prepared by one kernel. Oasis-Git's sgl-project/sgl-nvidia-mega#115 (open, needs sgl-project/sglang#53966) stages the verify metadata and mamba track ids beside the draft: 75.7 to 9.7 µs at TP16, one request. sgl-project/sgl-nvidia-mega#131 (open) cuts it further to 5.4 µs.
- Overlap scheduling across rounds (SGLang's overlap scheduler): hides host work behind the previous step, but the DFlash round's data dependencies limit it.

**Is this the best approach?** It is a good interim step that keeps every SGLang phase unchanged. Graph-captured or single-kernel metadata, as mega `main` is doing for DCP1, would remove the work rather than hide it, and is better once SGLang offers it for DCP.

#### RND7. Run the top-p sampled accept with block verification in one launch

| | |
| --- | --- |
| Phase | DFlash round: accept (sampled batches) |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/topp_accept.py` (`TopPAcceptPhase`, `build_refusal`), `sgl_nvidia_mega/kimi_k31/sm103/draft/topp_accept.py` (`TopPAccept`), `sgl_nvidia_mega/kimi_k31/sm103/draft/topp_accept.cuh`, `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime._accept`) |
| Default | on; switch: `SGLANG_NVIDIA_MEGAKERNEL_TOPP_ACCEPT` (development A/B, to be removed) |
| Numerics | changes arithmetic (distribution-equivalent): same target distribution, acceptance rule and bonus distribution as SGLang's sampled accept, with its own Philox draws; FP32 logits |
| Served shapes | SM100 and SM103; blocks of 2-32 tokens; up to 256 verify rows and 4,096 candidates per draft row; temperature and top-p (no top-k, no min-p); FP32 verify logits; vocabularies that fit an 8- or 16-CTA cluster. Measured at TP8/DCP8 on GB300 |
| Depends on | RND1 |
| Trace | ARIA group M17 (v11mk top-p accept, lever 2); original commits `5a8120b210`, `0cffde26b3`, `1ef024bff0`, `dccd819e6b`, `c78075de9e` |

**What it does.** SGLang's sampled accept on the gathered verify logits takes about 32 ops: a softmax and FlashInfer's AIR top-p renorm over the vocabulary, a scatter into a dense draft q, and `chain_speculative_sampling_triton` with block verification. One cluster kernel replaces it. Each verify row is a cluster of 8 or 16 CTAs that holds the row's FP32 values in shared memory:
- It computes e = exp(logits / T - max), with the max reduced over the cluster through distributed shared memory.
- A 4-level radix select over e finds the exact top-p threshold. Bin masses are exact integer sums of significands, then an FP32 scan against top_p x sum (as in FlashInfer's deterministic top-p). Ties at the threshold are kept.
- Tokens under a floor of (1 - top_p) x sum / (2V) can never be in the top-p set and are skipped. The rest go to a per-CTA list of up to 4,096 entries; an overflow falls back to a full scan.
- It reads the draft token's probability and the candidates' masses, and draws the bonus token by an exponential race (Philox draws).

The last CTA of a request decides the accepted length (block verification as in arXiv 2403.10444 Alg. 2, or per token) and the bonus. A candidate repeated in the pool is claimed by its lowest index. Top-k, min-p, non-FP32 logits and sizes beyond the scratch hand back to SGLang's accept, logged once.

**Why it helps.** SGLang's path writes and rereads full-vocabulary tensors several times over dozens of launches. The kernel reads each logit once into shared memory and decides in one launch.

**Constraints and drawbacks.**
- Results are not bitwise: the random draws differ from SGLang's, so only the distribution matches. The in-repo test (`test/unit/test_kimi_k31_topp_accept.py`) checks a CPU float64 model of the kernel's rule against SGLang's closed-form joint distribution of accepted length and bonus (chi-square, p >= 1e-3, 6,000 draws, V = 48; block and per-token rules, T 0.7, ties, duplicate candidates, drafts outside the top-p set). The GPU distribution test below is a campaign harness, not in the repository.
- It needs thread-block clusters (16 CTAs is a non-portable size) and 112 KB of shared memory per CTA: SM100/SM103 only. JIT at load takes about 11 s per rank.
- The scratch caps at 256 verify rows (16 MB of candidate records); wider rounds hand back.
- Not tested: SM100, TP1, per-token mode inside a server. A sampled accuracy comparison against native SGLang is still owed.

**Applicability.**
- Problem sizes: any block of 2-32 tokens. Vocabulary up to roughly 450k tokens (an FP32 slice per CTA over 16 CTAs; expected from the shared-memory budget, not tested).
- Parallel configs: any TP; it runs on the gathered logits.
- Concurrency: one cluster per verify row, up to 256 rows.
- Other models: any speculative decoding with gathered target logits and a top-p sampled accept (EAGLE, MTP, DFlash).
- To generalize: add top-k and min-p to the threshold pass; port it to other architectures through their own directory.

**Measured gain.** GB300, TP8/DCP8.
- Kernel alone, both paths as graphs, logits gather excluded, at 1 / 2 / 3 / 4 / 8 requests:
  - 5 rows per request: 40.8 / 40.9 / 41.5 / 53.4 / 67.7 µs against 184.3 / 196.3 / 207.9 / 219.3 / 283.1 µs;
  - 8 rows per request: 41.1 / 42.6 / 47.6 / 51.3 / 83.4 µs against 197.7 / 212.0 / 265.8 / 262.9 / 340.8 µs.
  - SGLang's eager path took about 450-475 µs.
- In the engine (~100.9k-token prompts, forced acceptance, 4 balanced ABBA jobs per block size, p50), this lever alone, added on top of the campaign's other lever in that A/B (the folded DSA index front, IDX1 and IDX2):
  - 4 drafted tokens: -0.25 / -0.19 / -0.23 / -0.20 / -0.26 ms at 1 / 2 / 3 / 4 / 8 requests;
  - 7 drafted tokens: -0.19 / -0.41 / -0.54 / -0.31 / -0.25 ms.
  - Added to the previous build without the other lever, the deltas were similar (-0.16..-0.38 ms).
- GPU distribution test (campaign harness): 9 cases x 4 scenarios x 100,006 draws per implementation, vocabularies 163,840 and 202,048. It covers top-p 0.95 and 1.0, T 0.7, 5 and 8 rows per request, 16 / 32 / 2,048 candidates, drafts outside the top-p set, flat rows and per-token mode. The lowest goodness-of-fit p-values against exact float64 theory were 0.070 for this kernel and 0.028 for SGLang's own path. The lowest kernel-vs-SGLang two-sample p was 0.118.
- PD GSM8K: 297/300 (7 drafted tokens), 198/200 (4 drafted tokens).

**Alternatives.**
- SGLang's path (FlashInfer `top_p_renorm_probs` plus `chain_speculative_sampling_triton`): exact reference, many launches.
- FlashInfer's `chain_speculative_sampling`: one launch, but it takes dense draft probabilities [batch, n, V] and has no block verification.
- A vocab-parallel accept that never gathers the logits (Oasis-Git, sgl-project/sgl-nvidia-mega#127, open): 122.1 to 56.5 µs at TP16. It supports the per-token rule only and declines top-p, top-k, min-p, TP1 and one-row blocks.

**Is this the best approach?** Yes for top-p with block verification on gathered logits; no library kernel covers that rule. At large TP, a shard-local accept like sgl-project/sgl-nvidia-mega#127, extended to top-p and block verification, would skip the logits gather and should win.

#### RND8. Decide the accept identically on every rank, with 16-CTA clusters and the commit in the same launch

| | |
| --- | --- |
| Phase | DFlash round: accept and accept commit |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/topp_accept.py` (`TopPAcceptPhase.run`, `WIDE_MAX_ROWS`), `sgl_nvidia_mega/kimi_k31/sm103/draft/topp_accept.py` (`TopPAccept.cluster_for_rows`), `sgl_nvidia_mega/kimi_k31/sm103/draft/topp_accept.cuh`, `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime._accept`) |
| Default | on; switches: `SGLANG_NVIDIA_MEGAKERNEL_TOPP_BROADCAST` (default 0; 1 restores the broadcast), `_TOPP_WIDE`, `_TOPP_WIDE_ROWS`, `_TOPP_SMEM` (development A/B, to be removed); `_TOPP_XCHECK` (check hook: all-gathers every n-th decision, not for serving) |
| Numerics | bitwise against the previous 8-CTA kernel (fixed-order reductions; same decisions for the same inputs and Philox offset) |
| Served shapes | as RND7; 16-CTA clusters up to 8 verify rows, 8-CTA clusters above; TP >= 1. Measured at TP8/DCP8 on GB300 |
| Depends on | RND7 |
| Trace | ARIA group M30 (tier A round lever L1); original commits `d03ce54d42`, `4342721804`, `3fab8ef6e4` |

**What it does.** Every rank already runs RND7 on the same gathered logits, draft block, candidates, q and Philox offset. With every reduction in a fixed order, every rank reaches the same decision bit for bit. The rank-0 multicast broadcast of the decision is therefore dropped. The deciding CTA also writes the committed block and its length (SGLang's `_commit_accept`) in the same launch. Up to 8 verify rows (one request at 5 or 7 drafted tokens), each row runs on a 16-CTA cluster instead of 8, which halves each CTA's slice of the vocabulary. The decider reduces over active rows only.

**Why it helps.** The broadcast was a cross-rank wait plus a launch on the accept's critical path. The separate commit was more launches. 16-CTA clusters shorten the radix select when the clusters for all rows fit on the GPU at once.

**Constraints and drawbacks.**
- It relies on bitwise-equal inputs on every rank: the gathered logits, and the draft's candidates and q. The campaign found 0 mismatches. At run time only the opt-in `TOPP_XCHECK` all-gather checks it, and no test sets that switch. A future nondeterministic draft kernel would make ranks diverge silently.
- The 8-row cap was tuned with the aux fc GEMM on the side stream beside the accept. At 12-16 rows, 16-CTA clusters took SMs from the GEMM: 83 µs against 74 µs (5 drafted tokens, 2 requests). The cap was not re-tuned after RND11 moved the GEMM later.
- In the engine the kernel ran 2x slower (81-87 µs against 35-44 µs alone) because the replicated 616 MB aux fc GEMM competed for HBM.

**Applicability.**
- Problem sizes: 16-CTA clusters help where rows x 16 CTAs fit in one wave.
- Parallel configs: any TP with replicated accept inputs.
- Concurrency: any.
- Other models: any speculative decoding whose accept inputs are replicated across TP ranks.
- To generalize: make the draft outputs provably rank-identical (or gather them), add a cheap periodic cross-rank check, and re-tune the cluster cap per GPU and overlap.

**Measured gain.** GB300, TP8/DCP8.
- Kernel: 43.6 to 35.5 µs at 6 rows and 43.7 to 35.5 µs at 8 rows; unchanged at 12. At 6 rows the radix phase went from 22.9 to 14.0 µs.
- In the engine (nsys, 5 drafted tokens, ~100k context) the sampling stage dropped by 19.0 µs at 1 request and 14.1 µs at 2.
- The whole round build, combined with RND3, RND4 and RND5: decode-only ABBA, ~100k-token prompts, forced acceptance, p50.
  - 5 drafted tokens: -0.046 (t -1.4) / -0.015 / -0.027 / +0.045 ms at 1 / 2 / 3 / 4 requests;
  - 7 drafted tokens: -0.099 (t -5.8) / +0.028 ms at 1 / 2 requests.
  - The hypothesis (-0.12..-0.17 ms at 1-2 requests with 5 drafted tokens) was falsified. The build was kept as the base of later work.
- Decisions matched the previous kernel on 1,400/1,400 requests. Cross-rank mismatches were 0 in 1,951 rounds x 8 ranks and in 12,651 GSM8K rounds. Real AL on GSM8K-1319 (7 drafted tokens) went from 5.529 to 5.513.

**Alternatives.**
- Rank-0 decides and broadcasts (NCCL, or the one-hop multicast box used before): robust to any input divergence, but one cross-rank wait per round.
- SGLang's `SGLANG_SPEC_TP_SYNC` (TP sync of the accept result): the same trade inside SGLang.
- A vocab-parallel accept (sgl-project/sgl-nvidia-mega#127) plus a separate commit kernel (sgl-project/sgl-nvidia-mega#128, open: accept window 58.6 to 42.1 µs): no logits gather, but a collective for the decision.

**Is this the best approach?** Yes when the accept inputs are replicated and deterministic: identical computation is cheaper than any broadcast. It should ship with a cheap periodic cross-rank check that a test covers. With non-deterministic drafts, keep the broadcast.

#### RND9. Split the aux append: project beside the accept, store after it

| | |
| --- | --- |
| Phase | DFlash round: aux append (draft context KV) |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`DFLASH_SPLIT_AUX_BINDINGS`, `K31DFlashRuntime._project_aux`, `_store_split_aux`, `_append_aux`, `_round`) |
| Default | on where SGLang's aux overlap is on (it follows `SGLANG_OPT_DFLASH_ROUND_GRAPH`, on under the K3.1 GB optimization switch) and the draft pool is not a sliding-window sub-pool; switch: `SGLANG_NVIDIA_MEGAKERNEL_R4C` (development A/B, to be removed) |
| Numerics | bitwise (scheduling only) |
| Served shapes | every served batch size; Domino drafts with SGLang's aux graphs. Measured at TP8/DCP8 on GB300 |
| Depends on | RND1; sgl-project/sglang#54680 (`aux_project` / `aux_store` bindings) |
| Trace | ARIA group M15 (R4-C); original commits `de2a17c985` |

**What it does.** The aux append writes the verified context into the draft's KV. It projects the verify's hidden states through the Domino context fc (a GEMM) and the draft layers' K/V, then stores the committed rows into the draft pool, the window ring and the corrector window. SGLang ran it in one piece after the KDA commit. The runtime binds SGLang's split version instead:
- the projection, which needs no accept result, launches on the aux side stream right after the verify;
- the store, which needs the commit lengths, launches after the accept.

The next round's draft joins the aux stream before it reads the draft KV.

**Why it helps.** The campaign trace at 1-3 requests showed 231-241 µs per round of exposed aux work after the KDA commit: the fc GEMM (101 µs) plus about 21 µs per draft layer for 5 layers, behind about 60 µs of eager corrector-location ops. Splitting it lets the projection run while the accept and the KDA commit run.

**Constraints and drawbacks.**
- The GEMM beside the accept competes for SMs and HBM. In later builds it slowed the top-p accept 2x (RND8), and RND11 moved its launch point for that reason.
- It needs SGLang's split aux bindings and aux graphs. A sliding-window draft sub-pool keeps the one-piece aux.
- The projection covers all verify rows, as the one-piece aux did, so rejected rows are still projected.

**Applicability.**
- Problem sizes: the gain is largest where the aux GEMM is long relative to the accept (small batches).
- Parallel configs: any. With a TP-split fc, SGLang's projection runs a collective and stays on the current stream.
- Concurrency: per batch size.
- Other models: any draft that conditions on target hidden states (DFlash, EAGLE-3 style).
- To generalize: nothing model-specific in the runtime. The split lives in SGLang's worker.

**Measured gain.** Per-lever toggle in the same engine. GB300, TP8/DCP8, ~100.9k-token prompts, forced acceptance (AL 3.391 / 4.014), p50, noise ±0.1-0.2 ms. This change alone saved:
- 7 drafted tokens: 0.13 / 0.05 / 0.06 / 0.02 / 0.19 ms at 1 / 2 / 3 / 4 / 8 requests;
- 4 drafted tokens: 0.11 / 0.10 / 0.14 / 0.17 ms at 1-4 requests, and -0.10 ms (slower) at 8.

Combined with RND6: 0.29 / 0.39 / 0.41 / 0.18 / 0.10 ms (7 drafted tokens) and 0.21 / 0.19 / 0.12 / 0.14 / 0.16 ms (4 drafted tokens). GSM8K: 297/300 and 197/200.

**Alternatives.**
- The one-piece aux after the commit (SGLang's default; mega `main`'s runtime): simple, but fully exposed.
- Capture the accept, the commit and the aux in round graphs (sgl-project/sglang#54666): removes launches but not the serial order.
- Shrink the aux GEMM (TP-split fc, `SGLANG_OPT_DFLASH_TP_AUX_FC`): 8x less weight traffic per rank, but it adds a collective.

**Is this the best approach?** Yes in principle: work that does not depend on the accept should not wait for it. Its value shrinks as the round's main stream gets shorter and the GEMM starts to compete with the accept. A smaller fc (TP-split, or folded into the verify's last layer) would help more than any launch point.

#### RND10. Store the committed aux rows with one kernel

| | |
| --- | --- |
| Phase | DFlash round: aux append store (draft pool, window ring, corrector window) |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/fused_aux_store.py` (`FusedAuxStore`, `_fused_aux_store_kernel`, `_resolve_target`), `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime.build_aux_store`) |
| Default | on where SGLang's worker captures store graphs and asks for it; switch: `SGLANG_NVIDIA_MEGAKERNEL_R5B` (part `store`; development A/B, to be removed) |
| Numerics | bitwise: the same bytes as SGLang's writers (the FP8 cast matched on all 65,536 BF16 bit patterns on GB300 with torch 2.14.1+cu130) |
| Served shapes | FP8 MLA draft pools, unpaged rows, DCP owner rule; a rank-local window ring; the corrector window; power-of-two head dims. Measured at TP8/DCP8 on GB300 |
| Depends on | RND9; sgl-project/sglang#54680 (the worker calls `build_aux_store`) |
| Trace | ARIA group M21 (R5-B, store part; SGLang item S10); SGLang commit `c94a293d07`, moved into this package in sgl-project/sgl-nvidia-mega#141 |

**What it does.** After the accept, the split store writes each request's committed rows of projected context into every MLA draft layer's KV pool, the window ring and the corrector's context window. SGLang does this with per-layer writers, about 96 small kernels in a graph (index math, FP8 casts, one scatter per layer and pool). One Triton kernel now does all of it from the device-side commit lengths. The grid is (rows, layers + corrector). A program writes one row of one layer:
- into the pool if the row is committed and its location's owner (`loc % dcp == rank`) is this rank;
- into the ring at its location;
- for the corrector, into the last committed window.

When SGLang's worker captures a store graph, it asks the runtime through `build_aux_store`. An unsupported layout returns a reason, and SGLang keeps its writers.

**Why it helps.** The 96 launch-bound kernels took about 170 µs, and the next round's draft waited for them. One kernel takes about 3 µs.

**Constraints and drawbacks.**
- It declines many layouts: ROCm, a non-standard layer router, a window sub-pool layer, overridden writers, `fp8_ds_mla`, non-FP8 pools, paged rows or a paged DCP buffer, a DCP window ring, a paged or DCP corrector window, and non-power-of-two dims.
- It reproduces SGLang's writer semantics by hand (the skip rules for slot 0, other ranks' slots and the corrector's sink row). A change in SGLang's writers needs a matching change here, and no digest pins them.
- No unit test for it is in the repository; the 31 GPU tests lived in the campaign.
- sgl-project/sglang#54680 as posted passes `corrector_context=None` to `build_aux_store`, while this runtime's `_store_split_aux` passes the corrector's pool indices. Whether the corrector rows are fused on that SGLang is unverified.

**Applicability.**
- Problem sizes: any rows; one program per (row, layer).
- Parallel configs: any DCP with the owner rule.
- Concurrency: any.
- Other models: any draft with several FP8 MLA KV layers written per round.
- To generalize: add paged layouts and other dtypes. Better: move it into SGLang as the writers' own fused path.

**Measured gain.** GB300, TP8/DCP8, ~100.8k-token prompts, forced acceptance.
- Store only against off: -0.13 / -0.20 / -0.08 / -0.20 ms (4 drafted tokens) and -0.09 / -0.33 / -0.32 / -0.17 ms (7 drafted tokens) at 1 / 2 / 4 / 8 requests.
- The store and the early store together against the previous build (combined with RND11's early store; matched ABBA, 2 jobs per arm): -0.140 / -0.174 / -0.131 / -0.152 ms (4 drafted tokens) and -0.153 / -0.159 / -0.100 / +0.115 ms (7 drafted tokens; above 1 request the jobs split by node).
- nsys: 96 ops (100 µs of kernels, 162 µs span) became one 3.1 µs kernel. The round-start region shrank from 213 to 81 µs (4 drafted tokens, 1 request).
- 0 mismatching rows in the engine.

**Alternatives.**
- SGLang's per-layer writers in a graph: exact, about 170 µs.
- Writing the rows from the projection kernel's epilogue: no separate store. But the projection runs before the accept, so it would write rows that may be rejected and need a rollback.
- A generic batched scatter (one kernel over a list of destinations): simpler, but it still needs the owner and window rules.

**Is this the best approach?** Yes as a kernel; one launch is the floor for this work. But it belongs in SGLang next to the writers it copies, so the two cannot drift apart.

#### RND11. Choose the aux launch points: store right after the accept, projection after the sampling kernel

| | |
| --- | --- |
| Phase | DFlash round: aux append scheduling |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime._round`, `_accept` `after_sample`, `_r5b_parts`, `ROUND_LEVERS`) |
| Default | on; switches: `SGLANG_NVIDIA_MEGAKERNEL_R5B` (part `early`) and `SGLANG_NVIDIA_MEGAKERNEL_L4` (development A/B, to be removed) |
| Numerics | bitwise (scheduling only; same graphs, same inputs) |
| Served shapes | wherever RND9 runs |
| Depends on | RND9, RND10, RND7 |
| Trace | ARIA groups M21 (R5-B, early part) and M31 (L4); original commits `2c860912c6`, `b6a2a4d094`, `6a3efa2d35` |

**What it does.** Two changes to when the split aux's parts are queued on the side stream:
- Early store (switch `SGLANG_NVIDIA_MEGAKERNEL_R5B`, part `early`): the store needs only the commit lengths, so it is queued right after the accept, beside the KDA commit, instead of after the commit and the publish.
- Late projection (switch `SGLANG_NVIDIA_MEGAKERNEL_L4`): the projection is queued once the accept's sampling kernel (argmax, top-p accept or the MK sampled accept) is queued, through an `after_sample` callback, instead of right after the verify. The side stream then starts the fc GEMM when that kernel ends.

**Why it helps.** Expected, not measured: The fc GEMM is a cuBLAS split-K kernel whose CTAs take a whole SM's registers. Beside the top-p accept it took 95 µs (5 drafted tokens, 1 request), against about 20 µs alone, and it slowed the accept. Starting it after the sampling kernel should keep both short. The early store should let the next round's draft stop waiting for a store queued behind the commit.

**Constraints and drawbacks.**
- Neither change moved the step. In the traces the aux chain did not gate the round: the next round started 6 µs after it ended at 1 request, and 17-19 µs before it ended at 2 requests.
- The early store queues behind the projection on the same stream, so moving its launch point changes little.
- The two switches add test cases (`test/unit/test_kimi_k31_round_levers.py`) without a proven gain.
- The runtime comment cites a 77 MB per-rank fc GEMM (a TP-split fc). The official recipe ran a replicated 616 MB fc. Which one the late-projection measurement used is not recorded.

**Applicability.**
- Problem sizes, parallel configs and concurrency: wherever RND9 runs.
- Other models: any round with side-stream work that competes with a short critical kernel. The lesson is general: queue a heavy side-stream kernel after the critical kernel it would slow down, not merely after its own inputs are ready.
- To generalize: nothing model-specific. Re-measure once the accept and round prep get shorter.

**Measured gain.**
- Late projection: isolated toggle, GB300 TP8/DCP8, 5 drafted tokens, one job each. Turning it on changed the step by +0.041 / +0.001 / +0.058 / +0.010 / +0.006 ms at 1-5 requests. Single-job noise was ±0.04-0.08 ms, so the effect is about zero.
- Early store: no early-only arm was run. The store and early store together (RND10) are about equal to the store-only result.

**Alternatives.**
- Keep one launch point (projection after the verify, store after the commit) and drop the switches: same speed today, less code.
- Stream priorities or SM partitioning (green contexts) for the side stream: limit the interference directly, but they are harder to tune and not graph-friendly everywhere.
- Shrink the GEMM (TP-split fc): removes the cause of the interference.

**Is this the best approach?** No proven gain. Keep the late projection only if the accept and round prep get shorter, which would put the aux chain on the critical path. Otherwise pick one schedule and delete both switches before merge.

#### RND12. Pre-warm one sampled round per batch size at start-up

| | |
| --- | --- |
| Phase | DFlash round: start-up (decode worker) |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime.prewarm`, `_prewarm_round`, `_tree_page`, `_ranks_in_step`), `sgl_nvidia_mega/kimi_k31/dflash/commit.py` (`KdaCommit.prewarm`), `sgl_nvidia_mega/kimi_k31/dflash/topp_accept.py` (`TopPAcceptPhase.rng_state`, `set_rng_state`) |
| Default | on whenever SGLang's worker calls `prewarm`; switch: none. No open upstream SGLang PR calls it yet |
| Numerics | n/a (start-up only; no request state changes; the top-p Philox offset is restored) |
| Served shapes | every round batch size up to the worker's `max_bs`, largest first; any TP. Measured on PD decode workers at TP8/DCP8, GB300 |
| Depends on | RND7, RND9, RND10; an SGLang caller (the campaign's SGLang `c4873b356`; sgl-project/sglang#52453 pre-warms only the stock aux graphs) |
| Trace | ARIA group M22 (v12mk-prewarm); original commits `fc0044438f`, `6f5aa34f36`, `1e30b78325`, `3ce61626f6` |

**What it does.** SGLang's start-up pre-warm captured only the stock round's aux graphs. The megakernel round uses other phases, whose first use happened on the first sampled request of each batch size: SGLang's split aux projection and store graphs, the top-p accept, the broadcast, and the KDA commit's CuTe compile. `prewarm` runs, for every batch size, a sampled round's phases past the verify on a zero block, in `_round`'s order: project, accept, early store, KDA commit. Commit lengths are 0, so the store writes no row. The KDA commit's slots are padded with -1. The top-p kernel's Philox offset is saved and restored. The draft and verify graphs are not replayed.

**Why it helps.** First use cost 4.2-4.6 s on the first sampled request of a batch size on a PD decode worker. Moving it to start-up removes that delay from user traffic.

**Constraints and drawbacks.**
- Each pre-warm round starts with a TP all-reduce. Without the verify's collectives, rank 0 ran ahead and overwrote the broadcast's one-round box before other ranks read it; one rank faulted at start-up. The sync costs little, and it also guards `TOPP_BROADCAST=1` now that the broadcast is off by default (RND8).
- Under DCP the KDA commit must compile for the allocator's widened page (`_tree_page`), not the server's page. The first version compiled the wrong one.
- Start-up grows by 2.3-2.9 s per decode rank.
- It does not cover the block-prep Triton kernel (RND4), and the first sampled request still waited 0.84 s.
- Upstream, sgl-project/sglang#54680 only documents the call.

**Applicability.**
- Problem sizes and concurrency: every round batch size up to the worker's `max_bs`.
- Parallel configs: any TP; the per-round all-reduce keeps the ranks in lockstep.
- Other models: any runtime whose round has lazily built pieces. The rule is general: pre-warm exactly the phases the served round uses, on dummy inputs that change no state, and keep ranks in lockstep with a collective.
- To generalize: compile kernels at build (AGENTS.md's "built at load"), and keep the pre-warm for graph captures only.

**Measured gain.** PD decode workers, GB300, TP8/DCP8. The first sampled request's delay went from 4.2-4.6 s to 0.84 s (4 drafted tokens) and 0.85 s (7 drafted tokens), measured alone; the < 0.5 s target was not met. After ready, 0 lazy graph captures, against 161 (7 drafted tokens) and 213 (4 drafted tokens) without it. PD GSM8K-100 scored 100/100 for both.

**Alternatives.**
- Lazy first use (the old behavior): no start-up cost, but seconds of delay on live requests.
- Compile and capture everything at build: the invariant the repository asks for. Graph captures need the KV pools sized, so some pre-warm remains.
- SGLang's stock pre-warm (sgl-project/sglang#52453): covers the stock round only.

**Is this the best approach?** Yes for graph captures that must wait for KV sizing. Kernel compiles (the KDA commit, the store and block-prep Triton kernels) should move to build at load. The SGLang call has to land upstream before this does anything on `main`.

### The Domino draft: layers, corrector head and rollout

#### DRF1. Run the Domino draft's decoder layers as one megakernel chain

| | |
| --- | --- |
| Phase | Domino draft: decoder layers |
| Code | `sgl_nvidia_mega/kimi_k31/draft/domino.py` (`DominoDraftLayers`, `chain_widths`, `MAX_CHAIN_ROWS`, `SPEC`), `sgl_nvidia_mega/kimi_k31/sm103/draft/layers.py` (`DraftLayerChain`), `sgl_nvidia_mega/kimi_k31/sm103/draft/kernels.py` (`DraftProducerTiled`, `ConvPrepare`), `sgl_nvidia_mega/kimi_k31/sm103/draft/attention.py` (`DraftAttention`), `sgl_nvidia_mega/kimi_k31/sm103/draft/mla.py` (`DraftMlaQuery`, `DraftMlaValue`), `sgl_nvidia_mega/kimi_k31/sm103/k3/mla/query.py` (`TILED_FROM`), `sgl_nvidia_mega/plugin.py` |
| Default | on; switch: none. Test hooks `SGLANG_NVIDIA_MEGAKERNEL_DRAFT_LAYERS_PARITY` and `SGLANG_NVIDIA_MEGAKERNEL_DRAFT_ATTENTION_HOOK` (no test sets either yet) |
| Numerics | changes arithmetic (distribution-equivalent: draft only, the target still verifies every token). The final draft hidden is within rel 2^-5 of an FP32 evaluation: own reduction order, the side-1 conv applied before the all-reduce, a fast-math sigmoid |
| Served shapes | draft graphs of whole blocks at 1-8 requests. TP8: up to 40 rows (4 drafted tokens at 1-8 requests, 5 at 1-6, 7 at 1-5). TP16: 6-64 rows. With or without DCP. GB300 |
| Depends on | DRF5; the rank-local draft window ring (RND2, sgl-project/sglang#54674); sgl-project/sglang#54680 |
| Trace | ARIA groups M11 (R3-J, v8mk draft graph) and M37 (v13.4mk-lb-cap-tp16); original commits `423550830d`, `7164c070b2`, `68cae96523`, `b2cec9b944` |

**What it does.** The Domino draft has five sliding-window MLA decoder layers with grouped dynamic convs. SGLang runs them as about 170 kernels per round, with two all-reduces per layer. `DraftLayerChain` runs them as one PDL chain per batch width. Projections are split-K GEMMs with one N tile, so each weight is read once. Each all-reduce is a hop: a GEMM producer stores its partial into multicast Lamport mailboxes, and the target's all-reduce consumer sums in rank order and adds the residual and RMSNorm. The attention runs fused_a, the query with the KV insert, and W_UV around SGLang's window core; under DCP-sharded draft KV it calls SGLang's whole MLA sublayer instead, logged once.

Two fixes are folded in. The gate|up buffer is now 2 x the per-rank intermediate width; it was sized for TP16, so TP8 wrote past it (the same fix as sgl-project/sgl-nvidia-mega#96, merged on mega main). And the chain skips widths below the tiled MLA query's minimum (`TILED_FROM`: 6 rows at TP16's 6 heads per rank); before, TP16 capture failed on the 5-row width.

**Why it helps.** Kernels per round fall from 162 to 77 (4 drafted tokens, one request). Each all-reduce, residual add and norm joins a producer/consumer pair, and PDL hides the launch gaps.

**Constraints and drawbacks.**
- Cost grows with rows: one producer pass per 8-row tile and one consumer cluster per row. The chain adds about 6.7 µs per row from 18 to 60 rows; SGLang's layers stay at 646-666 µs from 42 to 60 rows. Hence the TP8 cap of 40 rows (`MAX_CHAIN_ROWS`). TP16 has no measured crossover.
- Admission (`refusal_reasons`) fixes the layer shapes (q_lora MLA, 2-tap convs, hidden 7168, BF16 MLP), TP 8 or 16 and full decode graphs. Needs multicast memory (DRF2).
- About 4-5 % of draft tokens differ from SGLang's layers on short probes; real acceptance length did not change.

**Applicability.**
- Problem sizes: any block size, 1-8 requests, best at 40 rows or fewer.
- Parallel configs: TP8 and TP16. The megakernel attention needs a rank-local draft window; around SGLang's DCP core it gave no gain.
- Concurrency: the c16-c64 bands. At c96 the 42-row width (7 requests) falls back.
- Other models: drafts with this layer stack only.
- To generalize: a one-pass tcgen05 producer and a row-grouped consumer, then caps of 64 rows and 10 requests (expected -0.07..-0.15 ms at 7-10 requests, campaign plan estimate). Add tests that set the parity hook.

**Measured gain.** GB300, Kimi-K3.1-Pro FP4, TP8/DCP8, ~100k-token contexts, forced acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.391 at 4 drafted tokens, 4.014 at 7), decode step p50, same-node ABBA.
- Before the window ring, the chain alone was step-neutral (-0.07..+0.09 ms) against rank-local SGLang layers.
- Over the window ring, combined with DRF5: layers 450 -> 386 µs (one request) and 602 -> 484 µs (four), 4 drafted tokens; step -0.13..-0.30 ms at 1-8 requests. At 7 drafted tokens -0.05..-0.21 ms at 1-4 requests, neutral at 8 (above the cap).
- Row cap: at 40 rows the chain beat SGLang's layers by 0.44-0.62 ms; at 64 rows it lost by 0.05-0.63 ms.
- The width floor made TP16/DCP16 decode run with 4- and 5-token blocks.

**Alternatives.**
- SGLang's layers: no extra code, flat cost past 40 rows; about 170 launches.
- Mega main's draft chain (`draft/serving.py` with sgl-project/sgl-nvidia-mega#116): one-launch hops; one request at TP16, DCP1 only.
- Shard the replicated conv and fused_a projections (about 0.41 GB per rank per round, computed): fewer bytes per rank; adds a gather.
- A smaller draft, as vLLM's DSpark (336 vs 568 µs per round, one request, 5 drafted tokens): a model change, not a kernel change.

**Is this the best approach?** Partly. At 40 rows or fewer it beats SGLang's layers within the declared tolerance. It does not scale with rows, and the draft is still about 0.3 ms per round slower than vLLM's at 5-7 requests. A one-pass producer is better once 7 or more requests matter.

#### DRF2. Size the draft hops' mailboxes to the rows served, with one parity

| | |
| --- | --- |
| Phase | Domino draft: decoder layers |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/layers.py` (`LayerComm`, `compile_producer`, `compile_consumer`), `sgl_nvidia_mega/kimi_k31/draft/domino.py` (`DominoDraftLayers.__init__`) |
| Default | on; switch: none |
| Numerics | bitwise (addressing only) |
| Served shapes | as DRF1 |
| Depends on | DRF1 |
| Trace | ARIA group M11 (v9mk); original commit `25d5f06f4d` |

**What it does.** The chain's mailboxes were [10 hops, 2 parities, TP, 64 rows, 7168] BF16: 147 MB per rank at TP8. Serving replays parity 0 every round, and each hop has its own slot, so a slot is reused only one whole round later. The TP8 chain also serves at most 40 rows. The serving build now allocates one parity and only the widest served width's rows: [10, 1, 8, 40, 7168], 46 MB per rank. The hop kernels compile against the mailbox's row pitch. Tests keep both parities and 64 rows.

**Why it helps.** Symmetric multicast memory is taken before the KV cache is sized. The 101 MB per rank goes back to the KV pool.

**Constraints and drawbacks.**
- One parity is safe only while every round replays parity 0 from one stream. `forward` raises on a capture from a second stream. A schedule that overlapped two draft rounds would need both parities.
- The row pitch is fixed at build, so a wider width needs a rebuild. That matches the "built at load" rule.

**Applicability.**
- Problem sizes: the mailbox depth follows the widest served width (40 rows at TP8); a wider chain needs a rebuild.
- Parallel configs: any TP; the buffer scales with TP.
- Concurrency: independent of it. One parity is safe only while draft rounds do not overlap.
- Other models: any Lamport-mailbox exchange inside a CUDA graph.
- To generalize: size every mailbox from the widest captured width and the real reuse distance, not from a generic cap.

**Measured gain.** 147 -> 46 MB of mailboxes per rank. The KV pool grew 0.31 % per rank: 1,662,464 vs 1,657,280 tokens (PD decode, TP8/DCP8, 7 drafted tokens). The 8-GPU kernel test showed the served chain bit for bit equal to the full-size one at every width. No step effect is expected.

**Alternatives.**
- Keep 64 rows and 2 parities: simpler; 101 MB less KV per rank.
- Reuse the target's mailboxes: no extra memory; but `assert_disjoint` exists to stop exactly that aliasing, because the aux and the planned verify run beside the draft graph.
- NCCL or NVLS all-reduce: no persistent buffers; but separate kernels on a latency-bound chain.

**Is this the best approach?** Yes. It is a free memory win. It must change only if draft rounds start to overlap.

#### DRF3. Fold the conv's prepare side into the conv projection's split-K epilogue

| | |
| --- | --- |
| Phase | Domino draft: decoder layers |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/convgemm.py` (`ConvSplitKGemm`, `conv_row_order`), `sgl_nvidia_mega/kimi_k31/sm103/draft/layers.py` (`_Layer`, `DraftLayerChain._conv_projection`, `FOLD_ROWS`), `sgl_nvidia_mega/kimi_k31/sm103/draft/kernels.py` (`ConvPrepare`, `DraftProducerTiled`) |
| Default | on; switch: `SGLANG_NVIDIA_MEGAKERNEL_DRAFT_CONV_FOLD` (development A/B, to be removed) |
| Numerics | bitwise (x' equals `ConvPrepare`'s at 5-40 rows) |
| Served shapes | 12 rows or fewer: 4 or 5 drafted tokens at 1-2 requests, 7 at one request. Measured at TP8; the code also applies it in the TP16 Domino chain. GB300 |
| Depends on | DRF1 |
| Trace | ARIA group M35 (L6); original commit `267cd810e3` |

**What it does.** The grouped conv's side 0 mixes each token with the previous row of its own block: x'[t] = (b0 + d0) x[t] + (b1 + d1) x[t-1], where d comes from the conv projection. The chain ran each conv projection (7168 -> 1792) and then `ConvPrepare`: two PDL launches, 10 per round. `ConvSplitKGemm` permutes the projection's weight rows so that one 64-row M tile owns 16 whole channel groups. After the owner CTA stores its d tile, its epilogue warps apply side 0 to the batch's rows and write x'. The PDL trigger moves after the activation wait, so the kernel still acts as the residual fence that `ConvPrepare` used to provide. Above 12 rows the chain keeps the projection plus `ConvPrepare` on the same permuted weight.

**Why it helps.** The chain is latency-bound at small batches. The fold removes 10 launches and 10 dependent boundaries per round: the chain stream goes from 67 to 57 kernels.

**Constraints and drawbacks.**
- The epilogue's rows run on the owner CTA's 4 epilogue warps, so the fold loses at wider batches. Per round: -0.6 µs at 16 rows, +3.6 at 24, +25.6 at 40. Hence `FOLD_ROWS = 12`.
- Memory: one permuted copy of each conv projection, 2 x 25.7 MB per layer, 257 MB per rank. SGLang's own weights stay, because SGLang's layers still serve the wider widths.
- The one-launch fused hop reads d unpermuted, so the fold works only with tiled hops; the build raises otherwise.
- `ConvSplitKGemm` subclasses the vendored FlashInfer-derived `SplitKGemm` and edits its kernel, so it must follow changes to that class.

**Applicability.**
- Problem sizes: 12 rows or fewer (`FOLD_ROWS`); the owner CTA's 4 epilogue warps lose above that.
- Parallel configs: measured at TP8; the TP16 Domino chain takes the same path, untested.
- Concurrency: 1-2 requests with 4 or 5 drafted tokens, one request with 7.
- Other models: DFlash2-style conv drafts. More generally, any "GEMM, then a per-channel op that needs whole channel groups and a neighbor row", where one output tile can own whole groups.
- To generalize: spread the epilogue over more warps, or over the split-K CTAs.

**Measured gain.** Microbench on one GB300 (10 projections, L2 flushed, per round): -16.1 µs at 5 rows, -10.8 at 6, -12.2 at 8, -10.2 at 10, -9.4 at 12. In engine (nsys, TP8/DCP8, ~100k contexts): the chain took -20.6 / -11.4 µs with 5 drafted tokens at 1/2 requests, and -17.4 µs with 7 at one request. The step ABBA, combined with DRF8, was -0.026..-0.093 ms with SE about 0.05 ms, so it is noise-limited.

**Alternatives.**
- Fuse side 0 into the next kernel's prologue (fused_a): no permuted copy; but every split-K CTA of fused_a would recompute it.
- Permute SGLang's module weight in place and let SGLang's conv read it permuted: saves 257 MB; but it changes SGLang.
- The TP16 one-request draft chain (`chain.py`, the same fold in another form): only one 8-row block.

**Is this the best approach?** Yes at 12 rows or fewer. The memory copy is the weak point. It should go once the chain serves every width, or once SGLang reads the permuted weight.

#### DRF4. Write the draft's window core into the chain's latent in place

| | |
| --- | --- |
| Phase | Domino draft: attention core |
| Code | `sgl_nvidia_mega/kimi_k31/draft/domino.py` (`DominoDraftLayers._core`, `WINDOW_LATENT`) |
| Default | on; switch: `SGLANG_NVIDIA_MEGAKERNEL_DRAFT_WINDOW_LATENT` (development A/B, to be removed) |
| Numerics | bitwise (the same trtllm-gen kernel on the same inputs; the LSE was never read) |
| Served shapes | every width where the megakernel attention runs (DRF1): rank-local window, FP8 cache, unpadded heads |
| Depends on | DRF1; sgl-project/sglang#54680 (`TRTLLMMLABackend.forward_window_latent`) |
| Trace | ARIA group M13 (v9mk lever 3); original commit `d5178e152f` |

**What it does.** The chain's attention core went through SGLang's attention module. That ran the trtllm-gen sparse decode, an LSE kernel and a zero-key fixup, and then the chain copied the 61 KB output into its latent buffer for W_UV. With SGLang's backend hook `forward_window_latent(q, layer, forward_batch, out)`, the backend runs the same decode straight into the chain's latent buffer. It skips the LSE, because a rank-local window merges nothing. It skips the fixup, because every row owns at least its own key. When the call does not fit (DCP, padded heads, a non-FP8 cache, an autotune dummy run, too many rows), the backend returns False without launching anything. The module path then runs, and the choice is logged once.

**Why it helps.** Three kernels per layer, 15 per round, leave the critical path, and W_UV starts as soon as the decode ends. From the query's end to W_UV's end took 15 -> 10.5 µs per layer.

**Constraints and drawbacks.** It works only with SGLang's trtllm-gen MLA backend and only on rank-local windows. Under DCP-sharded draft KV the chain uses SGLang's whole sublayer anyway. It needs an SGLang hook that is still in an open PR.

**Applicability.**
- Problem sizes: every width where the chain's attention runs.
- Parallel configs: any TP, with rank-local draft attention only; DCP > 1 on the draft backend declines it.
- Concurrency: independent of it.
- Other models: any caller that needs no LSE, for example other sliding-window MLA drafts.
- To generalize: make "write into this buffer, no LSE" a general backend option, not a draft-only method.

**Measured gain.** nsys at TP8/DCP8, ~100k contexts, forced acceptance, same image with the switch on and off, 4 drafted tokens: -23 µs per draft round at one request and -21 µs at four. It is part of a step gain of -0.07..-0.26 ms measured together with DRF7, DRF10 and DRF2.

**Alternatives.**
- sgl-project/sgl-nvidia-mega#116 (mega main): plain multi-head attention over a head-space window cache. It also removes W_UK and W_UV; but it is DCP1-only and stores about 5.5-11x more bytes per cached row (BF16 64 + heads x 256 values against 576 FP8 bytes; computed for 6 and 12 heads).
- FlashInfer's MLA decode with `out=` and no LSE: the same idea through another library.
- A megakernel window core fused with W_UV: removes another launch per layer; it is new kernel work.

**Is this the best approach?** Yes as the smallest change that removes the waste. A fused megakernel window core is the next lever if the layer chain stays latency-bound.

#### DRF5. Run the whole draft as one CUDA graph, with the corrector's side work on forked streams

| | |
| --- | --- |
| Phase | Domino draft: graph structure |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/corrector.py` (`MegakernelCorrectorDraftSampler.capture_head_hook`, `capture_hook`, `_stage`, `_project`), `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (registers the hook on `capture_head_hooks`) |
| Default | on; switch: none of its own. The projections' fork point follows `SGLANG_NVIDIA_MEGAKERNEL_DRAFT_HEAD` (DRF7) |
| Numerics | bitwise (the same ops in the same order on other streams; the noise draws keep their order) |
| Served shapes | every captured draft-graph size the megakernel rollout serves (DRF9); TP8 and TP16 |
| Depends on | DRF1, DRF6, DRF9; SGLang's `capture_head_hooks` (on main) and the `corrector_sampler` binding (see constraints) |
| Trace | ARIA group M11 (v8mk); original commit `601ad78f66`; fork point changed by `a23a83276b` and `796d4cf0ed` |

**What it does.** With DRF1, the megakernel pool head (DRF6-DRF8) and the megakernel rollout (DRF9-DRF12), the Domino draft's whole forward is one SGLang draft CUDA graph per batch size. Some of the rollout's inputs do not depend on the layers: the block anchors, the 256-row context window and its validity, and each slot's Exp(1) noise. A hook at the graph's head stages them into static buffers on a forked stream, beside the layers. The corrector's two input projections of the layers' hidden states (a BF16 GEMM and an FP32 GEMM) run on a second forked stream. They run beside the lm_head GEMM when the one-launch pool serves (DRF8); otherwise they run after the GEMM, beside the selections. Both forks join before the rollout. Outside a capture, everything runs in line.

**Why it helps.** About 15 small ops (about 40 µs of kernel time at one request) and two GEMMs leave the critical path.

**Constraints and drawbacks.**
- DRF5-DRF12 run inside `MegakernelCorrectorDraftSampler`. The runtime builds it only when SGLang binds `corrector_sampler` as a builder. SGLang main does not bind it, and neither does sgl-project/sglang#54680. #141's description plans it as a follow-up. sgl-project/sglang#54251 binds the sampler instance instead, so one side must change. Until then the runtime declines the corrector and logs why.
- The forked GEMMs compete for SMs and bandwidth with the weight-bound lm_head GEMM. Next to cuBLAS they slowed it, which is why the fork point moved twice.
- It duplicates SGLang's sampler logic and reads private SGLang names (`_rollout_plan`), which is a contract risk.

**Applicability.**
- Problem sizes: any captured draft-graph size.
- Parallel configs: TP8 and TP16; no collective runs on the forked streams.
- Concurrency: helps most at small batches, where the draft is latency-bound.
- Other models: any captured graph whose tail needs inputs that are independent of its main chain.
- To generalize: land the `corrector_sampler` builder binding in SGLang, or move the staging into SGLang (sgl-project/sglang#54252).

**Measured gain.** Together with DRF1 (TP8/DCP8, ~100k contexts, forced acceptance, nsys), 4 drafted tokens: the head segment took 152 -> 98 µs at one request and 166 -> 106 µs at four. The draft phase took 824 -> 711 µs at one request. Moving the projections after the split-K GEMM saved another 5-11 µs.

**Alternatives.**
- sgl-project/sglang#54252: the same staging inside SGLang's `CorrectorDraftSampler`, plus the FP32 head slice converted once. It also helps the stock path and removes the duplication; but it is open.
- sgl-project/sgl-nvidia-mega#126: the two products as megakernel split-K GEMMs, which replaces about 23 µs per round on the critical path at TP16. It shortens the products rather than hiding them. The two approaches combine.
- Fold the products into the rollout kernel: two fewer GEMMs; but the 16-CTA rollout has almost no shared memory left.

**Is this the best approach?** The structure is right. The staging belongs in SGLang (sgl-project/sglang#54252) once it merges. The megakernel sampler should then replace only the head and the rollout.

#### DRF6. Build the corrector's candidate pool from per-rank top-K and one NVLink multicast all-gather

| | |
| --- | --- |
| Phase | Domino draft: corrector head |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/head.py` (`CorrectorPoolHead.build`, `select`, `refusals`), `sgl_nvidia_mega/kimi_k31/sm103/draft/pool_select.py` (`select_rank`, `select_pool`) |
| Default | on; switch: none |
| Numerics | bitwise pool set and base logits against SGLang's, except candidates tied at the pool's boundary (lowest index wins; -0 orders below +0). The pool's order differs; SGLang's is unspecified |
| Served shapes | TP 2 or more with a vocab-sharded lm_head and NVLink multicast; pool 2048; no uncorrected slots; every captured size the rollout serves |
| Depends on | DRF9 (built together); the corrector round runtime (RND1); sgl-project/sglang#52165; the `corrector_sampler` binding (DRF5) |
| Trace | ARIA group M03 (R2-D); original commit `5a715db765` |

**What it does.** The corrector re-scores one candidate pool shared by a block's draft slots. SGLang's `corrector_unary_scores` builds the pool as follows. At one request it all-gathers the full vocabulary's logits with NCCL and takes `torch.topk` of their max over the slots. At more requests it takes each shard's top K, all-gathers the scores and ids (two NCCL collectives), takes the top K, and all-reduces the chosen candidates' slot logits. `CorrectorPoolHead` does the same selection at every batch size with one collective. Each rank selects its shard's top K (2048) by the max over the slots. That is a CuTe radix select with one 8-CTA cluster per request: two 8-bit histogram rounds summed over DSMEM, and index-order compaction. Each rank then publishes those candidates' slot logits and ids in one multimem all-gather (SGLang's `triton_symm_mem_ag`, one NVLink multicast store per rank). Every rank runs the same select over the gathered world x K candidates.

**Why it helps.** One NVLink hop replaces one to three NCCL ring collectives, and the full logits are never gathered. The select is deterministic, so all ranks agree without a broadcast.

**Constraints and drawbacks.** NVLink multicast is required; the ranks agree on it, and without it the head stays SGLang's. Shards must cover the pool and split 2048 ways (`refusals`). The rollout refuses drafts with uncorrected slots, so this head never serves them. A request exchanges about 8 x 2048 x (slots + 2) BF16 values, about 295 KB at 7 slots (computed); that is cheap on NVLink.

**Applicability.**
- Problem sizes: a 2048 pool over the vocabulary shards; every captured size the rollout serves.
- Parallel configs: TP 2 or more with NVLink multicast; TP8 and TP16 (shards of 20480 and 10240); independent of DCP.
- Concurrency: one 8-CTA cluster per request in each select.
- Other models: any top-K over vocab-sharded logits: draft candidate pools, sharded top-k sampling.
- To generalize: a path without multicast, and uncorrected slots (sgl-project/sgl-nvidia-mega#125 serves them).

**Measured gain.** Measured together with DRF9 (TP8/DCP8, ~100k contexts, forced acceptance, 4 drafted tokens). The head kernels took 147 -> 88 µs at one request and about 260 -> 88 µs at 2-8 requests. Draft kernels fell from 367 to 197 per round. Head plus rollout took 0.62 -> 0.38 ms at one request. Step: -0.28..-0.57 ms at 1-8 requests, and -0.48 ms with 7 drafted tokens at one request.

**Alternatives.**
- SGLang's NCCL path: general; but 1-3 ring collectives per round.
- NCCL NVLS all-gather: one hardware hop; still a separate collective kernel with no PDL.
- sgl-project/sgl-nvidia-mega#125: one cluster of TP CTAs per request, tagged 64-bit words, uncorrected slots served, deterministic id order. At TP16 and one request, the scores step took 134.8 -> 65.8 µs.

**Is this the best approach?** The algorithm is right. Its three-launch form is replaced by DRF8.

#### DRF7. Run the pool head's lm_head GEMM as a read-once split-K GEMM

| | |
| --- | --- |
| Phase | Domino draft: corrector head |
| Code | `sgl_nvidia_mega/kimi_k31/dflash/head.py` (`CorrectorPoolHead.logits`, `vocab_tactic`, `VOCAB_SPLITK_MAX_ROWS`), `sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/projection.py` (`PreparedProjection`), `sgl_nvidia_mega/kimi_k31/dflash/corrector.py` (`HEAD_MODE`) |
| Default | on; switch: `SGLANG_NVIDIA_MEGAKERNEL_DRAFT_HEAD` (`splitk` default, `fork`, `0`; development A/B, to be removed) |
| Numerics | reduction order only: FP32 sums in two K halves before each logit's one BF16 rounding (rel L2 against FP32 1.66e-3, the same as cuBLAS); 0.2-0.3 % of logits differ from cuBLAS by one BF16 unit, so candidates tied at the pool's boundary may swap |
| Served shapes | up to 40 block rows (anchors included); wider batches keep cuBLAS |
| Depends on | DRF6 |
| Trace | ARIA group M13 (v9mk lever 4); original commit `a23a83276b` |

**What it does.** The pool head's shard GEMM (20480 x 7168 BF16 at TP8, 294 MB) ran on cuBLAS over the slot rows, with the corrector projections forked beside it. It now runs the megakernel's split-K projection over all block rows. The anchor rows are included, so the input is contiguous and needs no gather, and the select reads the slot rows through a strided view. The tactic is one N tile of the rows rounded to 8, split K 2, and up to 12 stages, so the weight is read once. The projections now fork after it.

**Why it helps.** The GEMM is weight-bound. Reading the 294 MB once, alone on the GPU, puts its end 43 µs after the layers, which is the bandwidth floor.

**Constraints and drawbacks.** The anchor rows' logits are computed and dropped: no extra weight bytes, 1/(K+1) wasted output. Above 40 rows cuBLAS is faster. There is one compiled tactic per captured width and a 1.6 MB logits buffer.

**Applicability.**
- Problem sizes: up to 40 block rows; cuBLAS wins above that.
- Parallel configs: any TP; at TP16 the shard is half the bytes.
- Concurrency: every batch whose block rows fit 40 (up to 8 requests with 4 drafted tokens, 5 with 7).
- Other models: any weight-bound GEMM with few rows: draft and MTP heads, the verify lm_head.
- To generalize: above about 40 rows, more N tiles (which re-read the weight) or a 2-CTA MMA.

**Measured gain.** One GB300, CUDA graph replay after an L2 flush, split-K vs cuBLAS: 56.5-57.5 vs 68.7-69.8 µs at 5-8 rows; 58.5-60.7 vs 64.8-68.7 at 10-32; 62.6 vs 64.7 at 40; 68.7 vs 64.6 at 64. In engine (TP8/DCP8, 4 drafted tokens, one request): the head took 98 -> 80 µs. The switch attribution splits that into -7..-11 µs for the split-K GEMM and -5..-11 µs for the fork order.

**Alternatives.**
- cuBLAS or nvjet: no code; 12 µs slower at 5-8 rows.
- An FP8 or NVFP4 draft lm_head: 2-4x fewer bytes; but it changes the draft's logits and needs an acceptance-length check.
- A top-K select fused into the GEMM epilogue: avoids writing and re-reading 20480 logits per row; but the tile top-K has to merge across CTAs.

**Is this the best approach?** Yes for a BF16 head at 40 rows or fewer. The next gain needs fewer bytes (a lower-precision draft head), not a better schedule.

#### DRF8. Build the candidate pool in one launch: select, multicast exchange, select

| | |
| --- | --- |
| Phase | Domino draft: corrector head |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/pool_head.cuh`, `sgl_nvidia_mega/kimi_k31/sm103/draft/pool_head.py` (`PoolHead`, `refusals`), `sgl_nvidia_mega/kimi_k31/dflash/head.py` (`CorrectorPoolHead.run_pool`, `serves_pool`), `sgl_nvidia_mega/kimi_k31/dflash/corrector.py` (`capture_hook`) |
| Default | on (with `SGLANG_NVIDIA_MEGAKERNEL_DRAFT_HEAD=splitk`, the default); switch: none of its own |
| Numerics | bitwise against DRF6's three launches. One exception: a published word whose two BF16 logits are both 0xFFFF (a NaN) is published as two 0x7FFF NaNs |
| Served shapes | the widths DRF7 serves (up to 40 rows); 1-15 slots; K a multiple of 64 and at most 4096; at most 512 threads per CTA (TP8 and TP16 fit) |
| Depends on | DRF6, DRF7 |
| Trace | ARIA group M35 (draft head H1); original commit `796d4cf0ed` |

**What it does.** After the GEMM, DRF6 ran three dependent launches without PDL: the rank select, the multimem all-gather (entry barrier, stores, exit barrier) and the pool select. `pool_head.cuh` does all three in one PDL launch of one 8-CTA cluster per request. It selects the rank's top K, publishes the candidates in 16-byte multicast stores into every rank's exchange row, and selects the pool from the world x K candidates. The exchange is Lamport: a word reads as empty until written, and a reader empties what it read. A per-request call counter picks one of two parities. The per-CTA counts come from the exchanged histograms, so no third exchange is needed. A peer that has not published within 60 s faults the rank. Because the selection is now short, the corrector projections fork beside the GEMM instead of after it.

**Why it helps.** The head goes from 4 launches to 2. Three non-PDL boundaries become one PDL boundary. The all-gather's two barrier round trips become one in-kernel multicast hop.

**Constraints and drawbacks.**
- It needs multicast memory and has no fallback; `PoolHead` raises at startup. One campaign c96 official run was lost this way, when `cuMulticastBindMem` ran out of memory on one decode node pair.
- All ranks must make their calls in the same order (graph replay guarantees this).
- It adds about 650 lines of CUDA, built JIT through SGLang's `load_jit`.

**Applicability.**
- Problem sizes: up to 40 rows, 1-15 slots, K a multiple of 64 up to 4096.
- Parallel configs: any TP world with multicast (TP8 and TP16 fit the 512-thread CTA limit).
- Concurrency: one 8-CTA cluster per request.
- Other models: "local select, multicast exchange, global select in one kernel" fits any distributed top-K: sharded top-k sampling, top-p accept over shards.
- To generalize: a unicast or NCCL fallback without multicast; one implementation shared with sgl-project/sgl-nvidia-mega#125.

**Measured gain.** Microbench on GB300 TP8 (8 ranks, L2 flushed, CUDA graph), head plus corrector projections. With 5 drafted tokens: 92.7 -> 75.9 µs at one request, 95.8 -> 82.3 at two, 105.6 -> 98.1 at four. With 7: 98.6 -> 77.1, 101.2 -> 80.8, 115.3 -> 99.7. In engine (nsys, TP8/DCP8): the head took -16.6 / -16.7 / -11.8 µs (5 drafted tokens, 1/2/4 requests) and -14.0 / -22.3 µs (7, 1/2). The step, combined with DRF3, was noise-limited (see DRF3).

**Alternatives.**
- DRF6's three launches: no extra CUDA code; about 17 µs slower.
- sgl-project/sgl-nvidia-mega#125: the same pattern, with one CTA per rank in the cluster, tagged words (no sentinel), and uncorrected slots served. Its own note says progress with more requests than co-resident clusters is unverified.
- A unicast fallback (peer stores over NVLink P2P) or an NCCL fallback: removes the startup failure.

**Is this the best approach?** It is the fastest measured, but not robust enough. Before filing it needs a fallback without multicast, or multicast reserved before KV sizing. It should also converge with sgl-project/sgl-nvidia-mega#125 into one implementation.

#### DRF9. Run the whole block's corrector rollout in one cluster launch

| | |
| --- | --- |
| Phase | Domino draft: corrector rollout |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/corrector_cluster.py` (`ClusterRolloutKernel`, `ClusterRollout`, `ClusterRollout.refusals`), `sgl_nvidia_mega/kimi_k31/dflash/corrector.py` (`rollout_batch_sizes`, `rollout_refusals`, `build_corrector_sampler`, `capture_hook`) |
| Default | on; switch: none |
| Numerics | reduction order only: SGLang's BF16 rounding points, FP32 sums in the kernel's own order, accurate `expf`, the same Exp(1) noise |
| Served shapes | corrector width 256 (4 heads x 64), 1-8 corrected slots, window 256, emb 256, pool a multiple of 1024; captured sizes whose clusters fit one wave (requests x 8 at most the SM count). Today it runs where DRF11 does not: 8 or more requests, and 3 or more with 4 drafted tokens |
| Depends on | DRF5, DRF6; sgl-project/sglang#52165; the `corrector_sampler` binding (DRF5) |
| Trace | ARIA groups M03 (R2-D) and M16 (P0b); original commits `5a715db765`, `06da929c51` |

**What it does.** The corrector rolls out the block slot by slot. Each slot and corrector layer does history attention, cross attention over a 256-row context window and an MLP; then come the output-head correction, the pool scores and the draw. SGLang runs this as about 30 small launches per slot, about 215 per round. `ClusterRolloutKernel` runs every slot of the block in one CuTe launch, with one 8-CTA cluster per request. Every CTA holds both streams in shared memory. Each phase splits its output columns over the 8 CTAs (a warp per column, 16 B of an output-major weight row per lane, a butterfly sum) and stores the results into every CTA's copy over DSMEM. A cluster barrier closes each phase: 16-17 per slot.

A later change (M16) adds a per-size choice. A captured draft-graph size runs this kernel only if its clusters fit one wave; larger sizes keep SGLang's rollout and head in their graphs. The choice is made at capture, the same on every rank. Before, one large captured size, for example graphs up to 32 requests, refused the kernel at every size.

**Why it helps.** About 215 dependent launches become one. Their cost was launch and dependency gaps, not arithmetic.

**Constraints and drawbacks.**
- The lane maps are fixed to the v2 corrector's shapes (`refusals`).
- The one-wave check uses the SM count, but an occupancy probe found only 15 8-CTA clusters co-resident on GB300. 16-19 requests would run a second wave without being refused; served configs stay at 12 or fewer.
- Per-slot latency is bound by the cluster barriers and by L2 weight loads (DRF10, DRF11).

**Applicability.**
- Problem sizes: the v2 corrector's shapes (width 256, 1-8 corrected slots, window 256, pool a multiple of 1024).
- Parallel configs: not tied to TP or DCP; measured at TP8.
- Concurrency: captured sizes whose clusters fit one wave (15 co-resident 8-CTA clusters on GB300).
- Other models: one persistent cluster per request for a whole serial rollout fits any small autoregressive head (correctors, EAGLE-style heads) whose per-step state fits a cluster.
- To generalize: take the one-wave limit from `cuOccupancyMaxActiveClusters`, and parameterize the lane maps.

**Measured gain.** Measured together with DRF6 (TP8/DCP8, forced acceptance). The rollout kernel took 407 -> 235 µs with 4 drafted tokens and 664 -> 379 µs with 7, at one request. The step gain is in DRF6. For the per-size choice, with draft graphs captured up to 32 requests, not choosing per size cost +0.2 ms at one request and +0.8-1.0 ms at 9-12.

**Alternatives.**
- SGLang's per-op rollout: no extra code; about 215 launches.
- sgl-project/sglang#54251: a one-launch rollout in SGLang itself (16-CTA clusters, bulk-copied weights, `st.async` exchanges, any batch). At TP16, one request and 7 drafted tokens it took 614 -> 360 µs. It helps every user, not only the megakernel.
- torch.compile: the rollout is already in a CUDA graph, so it would not remove the dependency gaps.

**Is this the best approach?** It was the right first step. DRF11 now beats it at up to 7 requests. For SGLang-wide use, sgl-project/sglang#54251 is the better home.

#### DRF10. Hide the 8-CTA rollout's phase latency, and compute each CTA's cross query locally

| | |
| --- | --- |
| Phase | Domino draft: corrector rollout |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/corrector_cluster.py` (`ClusterRolloutKernelR4F`, `r4f_enabled`, `local_query_enabled`) |
| Default | on; switches: `SGLANG_NVIDIA_MEGAKERNEL_R4F` and `SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT_LOCAL_QUERY` (development A/B, to be removed) |
| Numerics | bitwise against DRF9's kernel (tokens and q) |
| Served shapes | as DRF9 |
| Depends on | DRF9 |
| Trace | ARIA group M12 (R4-F, v9mk lever 2); original commits `b5b49e1bab`, `d97e38cd3a`, `6af5311491` |

**What it does.** It keeps DRF9's lane maps and arithmetic and changes four latency points:
- The layer loop is rolled, so a slot's body stays in the instruction cache.
- Each layer's rotated context keys and values are staged in shared memory once per launch.
- Each cluster barrier is split, and the next phase's weight loads issue between the arrive and the wait.
- No barrier closes a slot.

Second change: CTA c's context attention reads only head c/2's 64 query columns. Each CTA now computes those columns itself, with the same lanes and butterflies, instead of receiving them behind a cluster barrier. That removes one cluster barrier per layer and slot.

**Why it helps.** The rollout is a chain of dependent phases, about 17 barriers per slot at about 1.5 µs each, with L2 weight loads on the critical path. Loading during barrier waits hides that latency.

**Constraints and drawbacks.** Two A/B switches keep the old kernel alive. The barrier floor stays, so the gain stops at about 22 %.

**Applicability.**
- Problem sizes, parallel configs and concurrency: as DRF9.
- Other models: two patterns fit any cluster-synchronous kernel: issue the next phase's independent loads between arrive and wait, and compute a slice locally instead of exchanging it when the reader needs only that slice.
- To generalize: nothing beyond DRF9's limits.

**Measured gain.** Microbench on one GB300 (graph replay after an L2 flush, one request): 228 -> 175 µs with 4 drafted tokens and 374 -> 293 µs with 7. The local cross query added 175.2 -> 171.1 and 295.0 -> 285.8 µs. In engine (nsys, TP8/DCP8, 7 drafted tokens): 367.5 -> 294.2 µs at one request and 356.8 -> 285.6 at three. In the step, with one job per cell, 7 drafted tokens saved 0.32 / 0.04 / 0.21 / 0.09 / 0.01 ms at 1/2/3/4/8 requests; with 4 drafted tokens the effect was within noise. The cold first slot took 76 -> 46 µs.

**Alternatives.**
- mbarrier-signalled DSMEM stores instead of cluster barriers, and 16 CTAs: done in DRF11.
- SGLang's one-launch rollout (sgl-project/sglang#54251): see DRF9.

**Is this the best approach?** It was a good bitwise step. Today it matters only as the fallback for 8 or more requests and for 4 drafted tokens at 3 or more requests, where DRF11 does not run.

#### DRF11. Run the rollout on one 16-CTA cluster per request, with weights streamed through a shared-memory ring

| | |
| --- | --- |
| Phase | Domino draft: corrector rollout |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/corrector_cluster16.py` (`compile_rollout16`, `refusals16`), `sgl_nvidia_mega/kimi_k31/sm103/draft/corrector_cluster.py` (`MAX_BS16`, `ROLLOUT16_BATCHES`, `rollout16_batches`, `ClusterRollout.serves16`) |
| Default | on; switch: `SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT16` (overrides the table; development A/B, to be removed) |
| Numerics | reduction order only. Tokens equal DRF10's except at exact ties. The pool softmax normalizer sums 16 per-CTA partials instead of 8, so q differs by a few ULP (at most 4e-7 relative) |
| Served shapes | a 2-layer, width-256 corrector, pool exactly 2048, 1-7 corrected slots. Blocks of 5 or 7 drafted tokens at 1-7 requests; 4 drafted tokens at 1-2 requests. GB300 (non-portable 16-CTA clusters) |
| Depends on | DRF10 |
| Trace | ARIA groups M27 (R6-H04) and M36 (r12-cov fill); original commits `d9fefddf1b`, `9ed1a40064`, `6d1dedef31`, `49c980ac64`, `811c162f8b` |

**What it does.** DRF10's kernel spends about 41-43 µs per slot. Each CTA reloads about 0.75 MB of weights per slot from L2 with register loads, and there are 16-17 cluster barriers per slot. `ClusterRolloutKernel16` runs the same rollout on one 16-CTA cluster per request:
- Each phase's work is split over 16 CTAs, so each CTA moves half the bytes.
- A producer warp streams the weights each CTA will read, in reading order, into an 8-page (8 KB) shared-memory ring with TMA bulk copies, up to 8 pages ahead.
- Per-slot inputs are copied into shared memory once at entry.
- Exchanges are DSMEM `st.async` stores that complete on the receiver's mbarrier, so a CTA waits only for the bytes it needs.

A static table keyed on (corrected slots, captured batch size) picks this kernel. It is fixed at capture and the same on every rank.

**Why it helps.** Weight loads leave the critical path and run behind the exchanges and the latency-bound attention, and cluster-wide barriers disappear.

**Constraints and drawbacks.**
- One wave only. An occupancy probe found 7 co-resident 16-CTA clusters at this kernel's 212-220 KB of shared memory per CTA (14 at 100 KB), so `MAX_BS16 = 7` is a GB300 constant. At 8 or more requests a second wave costs +53 µs (5 drafted tokens) and +66 µs (7), so DRF10's kernel runs there.
- The kernel nearly fills shared memory, which allows at most 7 slots. The pool must be exactly 2048 and the corrector must have 2 layers.
- The table comes from serving A/Bs. 4 drafted tokens stay at 1-2 requests because 4 requests measured +0.059 ms, which is unexplained.

**Applicability.**
- Problem sizes: a 2-layer, width-256 corrector, pool exactly 2048, 1-7 corrected slots.
- Parallel configs: not tied to TP or DCP; measured at TP8.
- Concurrency: 1-7 requests (one wave of 16-CTA clusters). At c96 the 8-10-request band still runs the 8-CTA kernel (209 µs).
- Other models: a producer warp streaming weights into a shared-memory ring, plus mbarrier exchanges, is the general recipe for latency-bound small models in one cluster.
- To generalize: a build with 100 KB or less of shared memory, or two requests per cluster (expected -0.04..-0.065 ms at 8-10 requests, plan estimate). Query occupancy at build instead of using the constant.

**Measured gain.** Microbench on one GB300 (graph replay, L2 flushed, at 1-7 requests): 4 drafted tokens 167-171 -> 110-112 µs, 5 drafted 206-208 -> 132-134 µs, 7 drafted 282-286 -> 177-179 µs (25.3-25.6 µs per slot). In serving (nsys, 7 drafted tokens, 1-2 requests): 184-186 vs 285-288 µs. Step (TP8/DCP8, forced acceptance, decode-only ABBA):
- 7 drafted tokens: -0.054 ms at one request (4 jobs, noise-limited), -0.149 at two, -0.054 at four.
- 4 drafted tokens: -0.063 / -0.036 / +0.059 at 1/2/4 requests.
- Filling 5 drafted tokens to 7 requests: -0.070 +- 0.015 ms at 3/5/6 requests.

**Alternatives.**
- DRF10's 8-CTA kernel: fits 15 clusters; about 70-100 µs slower per round.
- sgl-project/sglang#54251: the same design family inside SGLang, serving any batch in several waves. It reported 360 µs at one request at TP16, against about 161-179 µs here; the setups differ and were not run side by side.
- Two requests per 16-CTA cluster, or a persistent grid over requests: lifts the one-wave limit; but it is new kernel work.

**Is this the best approach?** Yes for 1-7 requests. At 8-14 requests a lower-shared-memory variant should replace the 8-CTA fallback.

#### DRF12. Trim the 16-CTA rollout's per-slot and slot-0 latency

| | |
| --- | --- |
| Phase | Domino draft: corrector rollout |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/corrector_cluster16.py`, `sgl_nvidia_mega/kimi_k31/sm103/draft/corrector_cluster.py` (`ClusterRollout.restage_context`), `sgl_nvidia_mega/kimi_k31/dflash/corrector.py` (`_stage`, `_serves16`) |
| Default | on; switch: none |
| Numerics | bitwise against the previous 16-CTA kernel (tokens, q, history) |
| Served shapes | as DRF11 |
| Depends on | DRF11, DRF5 |
| Trace | ARIA groups M32 (L5) and M36 (r13-chain); original commits `520be7a6a5`, `b78d209a1c` |

**What it does.** Two rounds of trimming.

(a) One exchange fewer per slot. The pool-statistics exchange now carries each CTA's draw candidate, so the sampled draw needs no second exchange: 14 exchanges per slot instead of 15. The cluster re-evaluates the 16 candidates with the exact FP32 expressions and keeps the lowest index on a tie. Smaller changes in the same round:
- The reductions after that exchange run lane-parallel.
- The softmax max is max(score) / T.
- The cross query takes one pass.
- Context staging uses coalesced `cp.async` (4 rows x 128 B per warp instruction instead of one 2 KB-strided row per lane).

(b) Slot 0 without stalls. A helper warp owns the entry work, so the producer's weight stream never stops. It gathers the pool rows and copies the context window as six bulk copies of a layout that the draft graph's forked stream restages (DRF5). Key rows and cos/sin rows are XOR-swizzled by row % 8, so the rotation's row-per-lane reads no longer hit 8-way bank conflicts.

**Why it helps.** Steady slots were already about 21 µs. Slot 0 took about 36 µs because of entry staging and a producer stall.

**Constraints and drawbacks.** The restaged context costs a gather kernel on the forked stream and a 3.7 MB buffer (computed for 7 requests). Only 9-17 KB of shared memory is left, which blocks bigger restructures.

**Applicability.**
- Problem sizes, parallel configs and concurrency: as DRF11.
- Other models: the patterns transfer to other kernels:
  - fold a dependent second reduction into the first exchange by sending candidates;
  - keep a producer stream unblocked with a helper warp;
  - swizzle by row to avoid bank conflicts;
  - restage a layout upstream so a kernel can bulk-copy it.
- To generalize: nothing beyond DRF11's limits.

**Measured gain.** Microbench on one GB300 (graph replay, L2 flushed):
- (a) 5 drafted tokens: 132.2 -> 126.1 / 124.1 / 126.1 µs at 1/2/4 requests. 7 drafted tokens: 179.3 -> 170.1 / 171.2 / 173.2 µs. Later slots 22.1 -> 21.2 µs; entry 4.9 -> 3.0 µs.
- (a) plus (b), one request: 132.3 -> 117.9 µs (5 drafted tokens) and 179.4 -> 161.0 µs (7).
- A kernel-level proxy trial gave -15.6 µs per round (5 drafted tokens) and -17.1 µs (7).

There was no in-engine A/B of its own. It is inside the v16 stack (campaign groups M29-M36 together): -0.21..-0.47 ms per step at 1-5 requests with 5 drafted tokens. Officials for the whole stack: +2.46 % tok/s/user at c44 and +4.33 % at c64 1P7D.

**Alternatives.**
- Leave the 15th exchange and per-lane staging: simpler code; about 16 µs slower per round.
- A K-split o-projection with unnormalized partials: fewer phases; but it needs 16-32 KB of receive buffers that shared memory lacks.

**Is this the best approach?** It is good bitwise polish. Further gains need fewer phases per slot, not more staging: there are 14 exchanges and 33 CTA barriers per slot.

### Target verify: DSA indexer and MLA projections

#### IDX1. Fold the indexer's wk and weights_proj into the verify's MLA projection

| | |
| --- | --- |
| Phase | target verify: MLA layers (input projection) |
| Code | `sgl_nvidia_mega/kimi_k31/verify_binding.py` (`FOLD_INDEX_PROJECTION`, `folded_index_layout`), `sgl_nvidia_mega/kimi_k31/verify_spec.py` (`_projection_layout`, `_WidthProjection`, `_split_projections`), `sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/projection.py` (`_FOLDED_PITCHES`); SGLang half: `python/sglang/srt/kernel_plugins/nvidia/kimi_k31_verify_binding.py` (`K31VerifyHostBinding.weights_view`) and `kimi_k31_verify_dsa_binding.py` (`K31SparseVerifyHostBinding.weights_view`) in sgl-project/sglang#54680 |
| Default | on; switch: `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT=0` keeps the unfolded packing (development A/B, to be removed) |
| Numerics | bitwise for the `[qkv-a \| gate]` columns; the index-key and head-gate columns differ from stock's separate GEMMs in FP32 summation order only |
| Served shapes | every verify width that runs an index front: 1-32 rows (1-4 requests at 8 rows per request, 1-5 at 6 rows, 1-6 at 5 rows); TP8 (3648 -> 3840 rows) and TP16 (2880 -> 3072 rows); DCP1/8/16; GB300 |
| Depends on | sgl-project/sglang#54680; overlaps the open sgl-project/sglang#53968 |
| Trace | ARIA group M18 (fold part), PR-MAPPING row S09; R4-A (v8mk-vl); original commits `f6b0c8f328`, `e1efab6396`; SGLang `68cc1defa8`, `af216d0f59` |

**What it does.** SGLang's sparse-verify binding asks the plugin whether it declares `FOLD_INDEX_PROJECTION`. If it does, the binding packs each MLA layer's indexer `wk` [128, 7168] and `weights_proj` [32, 7168] after `[qkv-a | gate]` in the verify projection's one BF16 allocation, padded to the GEMM's 64-row M tile. The stock Parameters, and the indexer's merged `_wk_gate_weight` alias, become views of the packed tensor, so no weight is stored twice. One split-K GEMM then produces q-LoRA, the compressed KV, rope, the attention gate, the pre-LayerNorm index key and the head-gate logits from one read of the layer input. The folded pitch reuses the unfolded pitch's tactic (same M tile and split K), so the `[qkv-a | gate]` columns are bitwise the old ones. Widths without an index front (33-64 rows) run an unfolded GEMM over the first 3648 rows (`_WidthProjection`). The build checks that the folded rows are the indexer's own storage.

**Why it helps.** By itself the fold removes the index-K writer's GEMM (plus its split-K reduce) and the gate GEMM, and a second read of the 7168-wide input. Those GEMMs ran on side streams beside the projection, so the fold's own critical-path gain is small. Its value is what it enables: the index key and gate now sit in the projection's output row. One front kernel can do the rest of the index chain (IDX2, IDX3), and the TP-sharded projection can feed the indexer (IDX6).

**Constraints and drawbacks.**
- Needs BF16 `wk` and `weights_proj` of exactly [128, 7168] and [32, 7168]; anything else is a build error.
- 32 zero pad rows per MLA layer (0.46 MB, about 11 MB per rank) are stored and streamed: under 1% of the 55 MB layer projection.
- Cross-repo layout contract. sgl-project/sglang#53968 (open, the binding for mega main's query front) always packs `[q_a | kv_a | gate | wk | weights_proj]` without padding (3040 rows at TP16). With both, the fold only pads (`af216d0f59`). The two layouts must be reconciled before either merges.
- #141 is based on mega main before sgl-project/sgl-nvidia-mega#149, which folds the same rows; `dsa/verify.py` will conflict.

**Applicability.**
- Problem sizes: any row count; it gains only where a consumer reads the folded columns.
- Parallel configs: independent of TP (the indexer is replicated) and of DCP.
- Concurrency: all.
- Other models: any DSA model whose indexer `wk` / `weights_proj` read the same input as the q_a/kv_a projection (DeepSeek-V3.2-style). All packed parts must share one weight dtype.
- To generalize: take the index head dim and head count from the config in `folded_index_layout`; take the alignment from the GEMM's M tile.

**Measured gain.** Not separable from the front, since the same switch turns both on. Fold plus the first FusedIndexFront on the v8 build: -0.03..-0.14 ms per step where it runs (about 0). With ldmatrix and the 16-row cap, see IDX2. Expected about 0 alone, because the GEMMs it removes already overlapped the projection.

**Alternatives.**
- SGLang's stock indexer: a merged `[wk | weights_proj]` GEMM (`tiny_gemm_bf16` at small M) with `wq_b` on an alt stream. Pros: no cross-repo layout. Cons: a second read of the input and more launches.
- Oasis-Git's query front on mega main (sgl-project/sgl-nvidia-mega#111 / #149 with sgl-project/sglang#53968): the same fold, unpadded, at TP16/DCP1. Pros: SGLang always packs; no plugin flag. Cons: DCP1 only.
- vLLM's specialized decode (`pack_dsa_projection`): the same per-rank `[q_a | kv_a | gate | wk | ...]` weight.

**Is this the best approach?** Yes. It costs no memory, keeps the attention columns bitwise, and vLLM, mega main and this stack all converged on it. What is left is the contract: SGLang should pack one layout, and the plugin should only declare its alignment.

#### IDX2. FusedIndexFront: the index-K store and the index query in one kernel (1-16 rows)

| | |
| --- | --- |
| Phase | target verify: MLA layers (DSA index front) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front.cuh` (`k31_index_front`), `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front.py` (`FusedIndexFront`), `sgl_nvidia_mega/kimi_k31/dsa/verify.py` (`PreparedSparseVerifyMla`, `SparseVerifyIndexKey.run`), `sgl_nvidia_mega/kimi_k31/verify_binding.py` (`FUSED_FRONT_MAX_ROWS`, `small_front`) |
| Default | on at 1-16 rows; switches: `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT`, `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_ROWS`, `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL` (development A/B, to be removed) |
| Numerics | reduction order only: index keys bitwise to stock on identical inputs; dequantized index query within rel 1.1e-3 (FP32 summation order of `wq_b`) |
| Served shapes | 1-16 rows (1-2 requests at 8 or 6 rows per request, 1-3 at 5 rows); the kernel is built for 1-64; TP8/TP16; DCP1/8/16 (stores at the rank-local slot); GB300 |
| Depends on | IDX1; the DCP q mailbox (DCP2) on the DCP path |
| Trace | ARIA groups M18 and M19 (row cap); R4-A (v8mk-vl), R5-A (v12mk-verify); original commits `f6b0c8f328`, `e1efab6396`, `fb054bcb3f`, `15ae440597`, `72e090785c` |

**What it does.** One PDL kernel per MLA layer runs the whole index chain from the folded projection row:
- the index key: LayerNorm (FP32 affine), FP8 E4M3 with stock's per-token scale rule, and the store into the index-K page at the token's (rank-local) slot;
- the index query: RMSNorm of q_a, the `wq_b` GEMM (4096 x 1536, BF16 `mma.sync`, FP32 accumulation, one BF16 rounding), per-head amax and FP8 quantization of the 32 index heads;
- the head weight `bf16(gate * 32^-0.5) * scale * 128^-0.5`.

The grid is 32 index heads x an 8-CTA cluster (256 CTAs). Each CTA stages its 16 `wq_b` rows (48 KB) before `griddepcontrol.wait` and walks the rows in 16-row tiles. A head's amax meets through DSMEM. Fragments load with `ldmatrix.x4`. The kernel replaces the index-K writer (GEMM, LayerNorm, `fused_store_index_k_cache`), the gate GEMM, and the index-query chain (the 1-8-row FusedIndexQuery, or RMSNorm + `wq_b` mm + quant).

**Why it helps.** It removes four to six launches and two side-stream GEMMs per MLA layer. Alone the front takes 6.2-6.5 µs at 1-16 rows; ldmatrix brought it down from 6.4-8.4 µs. In serving, most of the step gain came from retiring the side-stream writer and gate GEMM, which shared SMs and HBM with the projection. The critical interval (projection end -> top-k start) moved only -1.1 to -1.8 µs. Beside the 96-CTA MLA query the front takes about 11.5 µs instead of 6.2, because register use stops the two kernels from sharing an SM.

**Constraints and drawbacks.**
- The 16-row cap comes from an in-engine sweep. With the front at every width, the step gained 0.06-0.13 ms at 5-16 rows, was neutral at 20-32 rows and lost 0.14-0.22 ms at 40-64 rows (18 µs beside the query, 10 µs alone).
- Hard-coded shapes: 32 x 128 index heads, q_lora 1536, 64-token planar pages. NoPE without Hadamard only (`verify_spec` refuses other indexers).
- 256 CTAs at 2 per SM hold 128 of 152 SMs, so the front competes with the MLA query and the score.
- Hand-written CUDA that copies stock's rounding points. It must follow any change to SGLang's index-K layout or scale rule.

**Applicability.**
- Problem sizes: 1-16 rows at any context length.
- Parallel configs: any TP; DCP through the rank-local slot (-1 skips the store).
- Concurrency: 1-2-request steps. These dominate decode time at c16-c44.
- Other models: DSA indexers with NoPE keys. DeepSeek-V3.2-style indexers add RoPE and a Hadamard rotation, which the kernel would need.
- To generalize: parameterize heads and dims; add RoPE and Hadamard; re-measure the row cap beside the real co-running query on each GPU.

**Measured gain.** Final v12 defaults vs v11 (fold plus front at 16 rows or fewer, everything else off). Setup: GB300, TP8/DCP8, ~100k-token contexts, decode-only ABBA with forced golden acceptance. With 8 rows per request (7 drafted tokens): -0.20 / -0.10 ms per step at 1 / 2 requests. With 5 rows per request (4 drafted tokens): -0.06 / -0.11 ms. At 4 and 8 requests (front off): within ±0.02 ms. Includes IDX1. Projected +0.7-0.9% throughput at c24/c44.

**Alternatives.**
- SGLang's stock chain (merged GEMM and `wq_b` GEMM on two streams, then a fused q-quant kernel beside LayerNorm + store). Pros: library code. Cons: four or more launches and a fork per layer.
- Oasis-Git's query front on mega main (#111 / #149 / #113). The 1-8-row index query kernel (`kQF`) stores the index keys itself, runs on one PDL stream at DCP1, and L2-prefetches the logits' pages. Pros: no fork or join. Cons: at most 8 rows; DCP1 only.
- vLLM's IndexFront. In a same-node capture at 6 rows it takes 7.2 µs, and its chain from projection end to score end is 8.7 µs against MK's 15.8. The win is schedule: vLLM's front does not share SMs with the MLA query at that moment.
- An autotuned row cap. Timing kernels alone would pick 32-64 rows, which lost 0.14-0.22 ms in serving. A tuner would need to time the whole layer inside the graph.

**Is this the best approach?** No, not at 1-16 rows. It is the best MK kernel measured there: running the 64-CTA front at every width was not faster at 5 rows beside the real query (13.6 vs 13.0 µs). But its chain is about 7 µs per MLA layer (about 0.17 ms per step) slower than vLLM's at 6 rows. The fix is to schedule the front away from the MLA query: front on main with the query forked late (IDX4), or hidden under the projection as vLLM does. Re-measure `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT=2` on the v16 stack before deleting it.

#### IDX3. SmallIndexFront: a 64-CTA index front with a TMA weight ring (17-32 rows)

| | |
| --- | --- |
| Phase | target verify: MLA layers (DSA index front) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front_s.cuh` (`k31_index_front_s`), `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front_s.py` (`load`), `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front.py` (`SmallIndexFront`, `SMALL_LAYOUT`), `sgl_nvidia_mega/kimi_k31/verify_binding.py` (`FRONT_MAX_ROWS`, `small_front`) |
| Default | on at 17-32 rows; switches: `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL`, `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_ROWS`, `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_TMA` (development A/B, to be removed) |
| Numerics | reduction order only vs the stock chain it replaced at 17-32 rows (top-2048 overlap >= 99.9% on the worst row, index-K bytes identical); the TMA feed is bitwise vs the cp.async ring |
| Served shapes | 17-32 rows (3-4 requests at 8 rows per request, 3-5 at 6 rows, 4-6 at 5 rows); the kernel is built for 1-32; TP8/TP16; DCP1/8/16; GB300 |
| Depends on | IDX1; same arithmetic as IDX2; IDX4 for its stream order |
| Trace | ARIA groups M26 and M34 (TMA feed); R6-H02 small front, v13mk front rows, wide fronts (v15mk-wf); original commits `34baef46fb`, `d4e5689be1`, `3d4bd7d80d` |

**What it does.** It runs IDX2's arithmetic on 64 CTAs: 32 heads x a 2-CTA cluster. Each CTA owns 64 `wq_b` rows of its head and streams them in 12 K-chunks of 128 through a 6-stage ring. The first 6 chunks land before the PDL wait. After the wait it normalizes all 32 rows or fewer into shared memory once and multiplies them in one pass (no 16-row tiles). The two K halves add in a fixed order. Each 64 x 128 chunk lands as two 64 x 64 TMA tiles (128-byte swizzle, one thread, one mbarrier per stage) instead of 1024 16-byte cp.async copies.

**Why it helps.** Between 17 and 32 rows FusedIndexFront needs two row tiles and 128 SMs, and the old stock chain ran several nvjet GEMMs in series. The small front leaves about 88 SMs to the MLA query and the score. In single-GPU chain stamps, its chain to the tcgen05 score ends 3-6 µs per MLA layer earlier than FusedIndexFront's at 20-32 rows. The cp.async issue rate had capped the weight fill at about 50 GB/s per SM. With TMA the front takes 11.9 / 12.2 / 13.6 µs alone at 18 / 24 / 30 rows (was 13.1 / 13.5 / 14.5). Beside a 96-CTA occupier it takes 13.3 / 13.9 / 15.4 µs (was 15.2 / 17.2 / 19.2).

**Constraints and drawbacks.**
- The 32-row cap is shared memory: about 210 KB per CTA (96 KB ring plus a 96.5 KB activation tile). 64 rows would need a 193 KB activation tile.
- Alone it is slower than FusedIndexFront at 16 rows or fewer (7.7 vs 6.1 µs at 5 rows), because only 64 SMs pull the 12.6 MB `wq_b`. It only wins under contention.
- One CTA per SM at 197 registers: it cannot share an SM with the MLA query. On a side stream it ran in two waves (56 + 8 CTAs) until IDX4 moved it.
- The 18-row cell measured +0.047 ms in the in-engine screening, a small loss.

**Applicability.**
- Problem sizes: 17-32 rows. A planned row split (4-CTA clusters = 2 K halves x 2 row halves, `wq_b` TMA-multicast to both halves) would serve 33-64 rows. It is expected to save 0.10-0.29 ms at 36-60 rows; not built.
- Parallel configs: as IDX2.
- Concurrency: the c44-c104 points, where steps carry 3-5 requests.
- Other models: as IDX2. The pattern applies to any small-M GEMM with an epilogue that shares the GPU with a concurrent critical kernel: few CTAs, a TMA ring over the whole weight slice, all rows in one pass.
- To generalize: derive the cap from the shared-memory budget and the CTA count from the SM count; add multicast for more rows.

**Measured gain.** In-engine screening on the v13 build (GB300, TP8/DCP8, ~100k contexts, 6 rows per request, forced acceptance): -0.181 ms per step at 4 requests (24 rows), +0.047 ms at 3 requests (18 rows), no change at 1-2 requests (front not used). The TMA feed was measured as a microbenchmark only. Its step share is inside IDX4's combined result.

**Alternatives.**
- FusedIndexFront at 17-32 rows: measured neutral at 20-32 rows.
- The stock chain: at 42 rows it takes 31.7 µs from projection end to score end, against vLLM's 19.7.
- vLLM at 24 rows: two SplitKGemm index GEMMs (about 7 µs each) plus DsaIndex, a 16.2 µs chain. MK takes 14.6 µs after IDX4.
- Fold `wq_b` into the MLA query's split-K q_b, since both read the normalized q_a. Pros: one kernel fewer. Cons: changes the query kernel.
- Split the SMs with green contexts (query on 40-48 SMs). Tried: at 16 rows or fewer it added at most 0.25 µs beyond swapping in this front.

**Is this the best approach?** Yes at 17-32 rows on GB300. With IDX4 the chain (14.1-16.3 µs) is below vLLM's 16.2 µs at 24 rows. The answer flips above 32 rows (shared memory), or on a GPU where FusedIndexFront fits beside the query.

#### IDX4. Run the index front first on the main stream and fork the MLA query after the score (17-32 rows)

| | |
| --- | --- |
| Phase | target verify: MLA layers (stream schedule of the DCP sparse verify) |
| Code | `sgl_nvidia_mega/kimi_k31/dsa/verify.py` (`PreparedSparseVerifyMla._run_mailbox_front_on_main`, `VerifySelection.run`), `sgl_nvidia_mega/kimi_k31/verify_binding.py` (`FRONT_ON_MAIN`, `FRONT_ON_MAIN_SMALL`, `QUERY_AFTER_SCORE_SMALL`) |
| Default | on at 17-32 rows under DCP; switches: `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_MAIN`, `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_QUERY_LATE` (development A/B, to be removed). `SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT=2` (front on main at every front width) is opt-in, off, and used by no measured run on the v12-v16 builds |
| Numerics | bitwise (stream order only) |
| Served shapes | 17-32 rows on the DCP q-mailbox path (DCP8/DCP16); DCP1 and 1-16 rows keep the side stream |
| Depends on | IDX3, IDX5, the DCP q mailbox (DCP2) |
| Trace | ARIA group M34 (and M18's `INDEX_FRONT=2` option); R9-MK-ROW-FRONTS C2, wide fronts (v15mk-wf / v16mk); original commits `07ecd97e5b`, `5566d64a21`, `1462de8a78`, `e1efab6396`, `7909db22ad` |

**What it does.** By default the DCP mailbox path forks the index chain (front -> score -> top-k exchange) onto the index stream behind an event wait on the projection. Main runs the MLA query (KV insert, q-mailbox publish, QueryWait). At SmallIndexFront widths this swaps the streams. The front, score and top-k exchange run on main, PDL-chained right behind the projection, and the MLA query moves to the side stream. The query forks only after the score has been enqueued: `VerifySelection.run` records a `scored` event. It then runs beside the top-k push and exchange rather than beside the score. The sparse core joins both streams.

**Why it helps.**
- PDL works only between consecutive kernels on one stream. On the side stream the front starts after the projection completes. On main it launches while the projection drains and stages `wq_b` before its wait.
- The SMs are over-subscribed. The 96-CTA query (206 registers x 256 threads, about 122 KB) holds 96 of 152 SMs, so the 64-CTA front (about 210 KB each) ran in two waves: 18.6 µs at 24 rows. On main the front launches first. The query has about 20 µs of slack before the core and takes the SMs that are left.
- Front on main alone: the front drops from 18.6 to 13.6 µs, and projection end -> top-k push end from 31.4 to 29.1 µs at 24 rows. But the query, forked behind the projection, then shared SMs with the 152-CTA score: the score ended 9.6 µs after the front instead of 4.4. Forking the query after the score fixes that.

**Constraints and drawbacks.**
- Only `_run_mailbox` (DCP > 1) has this order.
- It relies on the query's slack. If the query grows longer than the chain, delaying it lengthens the layer.
- The win depends on the kernels' CTA, register and shared-memory sizes and on their PDL release points. A change to any of them can flip it; the unit test covers both orders.
- At 16 rows or fewer, the same front-on-main order measured -0.11..+0.05 ms in early A/Bs on the v8 build and was not adopted.

**Applicability.**
- Problem sizes: any width where the chain kernels and the query cannot share SMs.
- Parallel configs: DCP > 1 here. At DCP1, mega main's one-stream schedule plays the same role.
- Concurrency: the 3-5-request steps of c44-c104.
- Other models: any MLA + DSA layer whose index chain runs beside an MLA query (DeepSeek-V3.2-style). The general rule: when a short critical chain and a kernel with slack together exceed the SMs, PDL-chain the critical work behind its producer and fork the slack kernel late.
- To generalize: decide per width from occupancy (CTAs x registers and shared memory against the SM count), not a row table; re-measure at 1-16 rows.

**Measured gain.** The three wide-front pieces together (TMA feed from IDX3, front on main, query after score) vs the v14 build. Setup: GB300, TP8/DCP8, ~100k contexts, 6 rows per request, decode-only ABBA, forced acceptance. Result: -0.235 ms per step at 3 requests, -0.352 ms at 4 requests, -0.007 ms at 2 requests (unchanged path). A crossover ABBA on the merged overlay measured -0.133 / -0.226 ms. In-engine nsys: projection end -> score end went from 23.1 / 23.9 / 25.8 to 14.1 / 14.6 / 16.3 µs at 18 / 24 / 30 rows; the MLA/DSA-front stage dropped 161-191 µs per step. Front on main alone (captures): -0.054 to -0.069 ms per step.

**Alternatives.**
- The index chain on a side stream (the previous default). Pros: simple. Cons: two waves at 17-32 rows.
- One stream for everything (Oasis-Git's DCP1 schedule on mega main, ported from vLLM's "late front" order). Projection -> index query -> logits -> top-k -> MLA query -> core run on main with no fork or join. Pros: PDL edges everywhere. Cons: under DCP the query must publish to the mailbox before the cross-rank gather, so a fully serial order delays it.
- Green-context SM partitioning: tried; it does not beat the chain's floor.
- Cut the query's registers so it can share SMs with the front: not tried; needs kernel work.

**Is this the best approach?** Yes for DCP > 1 at 17-32 rows: bitwise, no new kernel, -0.24 / -0.35 ms measured. Two follow-ups: choose the order from occupancy instead of a row table, and re-measure 1-16 rows on the v16 stack, since the score and the latent changed since the v8 test.

#### IDX5. tcgen05 IndexerScore: DeepGEMM's FP8 paged logits, one query block per request, PDL pre-wait staging

| | |
| --- | --- |
| Phase | target verify: MLA layers (DSA index score) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score_tc.cuh`, `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score_tc.py` (`TcIndexerScore`), `sgl_nvidia_mega/kimi_k31/dsa/verify.py` (`VerifySelection.run`, `VERIFY_SCORE_WIDTHS`), `sgl_nvidia_mega/kimi_k31/verify_binding.py` (`INDEX_SCORE_TC`, `INDEX_SCORE_ROWS`); opt-in predecessor `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score.py` (`IndexerScore`) |
| Default | on; switches: `SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE` ("2" tcgen05, "1" the mma.sync scorer, "0" DeepGEMM), `_INDEX_SCORE_ROWS`, `_INDEX_SCORE_TC_WG`, `_INDEX_SCORE_TC_STAGES`, `_INDEX_SCORE_TC_PRE`, `_INDEX_SCORE_CTAS` (development A/B, to be removed) |
| Numerics | bitwise (DeepGEMM's logits on every row's valid range) |
| Served shapes | every verify width up to 64 rows with 5, 6 or 8 rows per request (the kernel takes 1-8 rows and 1-64 requests; built for 5/6/8); TP8/TP16; DCP1/8/16; SM100 family only |
| Depends on | none; it gains most PDL-chained behind IDX2 / IDX3 on one stream |
| Trace | ARIA groups M25 and M19 (mma.sync scorer); R5-A, R6-H02 (v13mk-idx) -> v12mk-r2-stack default; original commits `80fcbf1d65`, `5a8181965c`, `e3be1e264e`, `15ae440597`, `727fd0ba78` |

**What it does.** It adapts DeepGEMM 0.2.9's legacy SM100 FP8 paged MQA-logits kernel and keeps its UMMA columns and FP32 reduction, so the logits match bit for bit. It changes four things:
- One Q block per request: UMMA_N = rows x 32 heads (160 at 5 rows, 256 at 8), so a request's index K streams once. DeepGEMM's 4-row Q blocks stream it twice at 5-8 rows.
- A PDL launch. Before `griddepcontrol.wait` it reads the step metadata and TMA-stages the "settled" index-K pages, written by earlier steps. After the wait it loads the front's query, its weights and the pages that hold this step's keys.
- Head weights in shared memory.
- A static (request, key-split) partition over one CTA per SM instead of DeepGEMM's schedule metadata.

It is compiled with nvcc at load for the served widths against the installed DeepGEMM headers, cached on disk, and launched with `cuLaunchKernelEx`. An earlier MK scorer (mma.sync on exact f16 HMMA) matched DeepGEMM within 3e-7 but was slower at every width: +9.7 vs +5.8 µs behind the front at 5 rows. It remains opt-in.

**Why it helps.** Alone (24 layers, L2 flushed, DCP8 rank shapes at ~100k context) the score takes 3.38 vs 5.25 µs at 5 rows, 4.91 vs 6.96 at 20 rows and 6.28 vs 8.41 at 40 rows. Behind the folded front with 6 rows per request it saves 2.30 µs per MLA layer at 1 request (12.93 -> 10.63) and 1.45 µs at 2 requests. That is an expected -0.055 / -0.035 ms per step.

**Constraints and drawbacks.**
- SM100 family only (tcgen05, TMEM, an `sm_100a`/`sm_103a` cubin).
- Needs nvcc on the serving node and DeepGEMM's `legacy/impls/sm100_mqa_logits.cuh`. If a DeepGEMM upgrade drops that header, the build fails at load; there is no silent fallback.
- A vendored copy of DeepGEMM code (MIT notice kept). It stays bitwise only while upstream keeps the same arithmetic.
- 8 rows per request at most, and 32 x 128 heads hard-coded. A 64-head indexer would fit only 4 rows per request in one 256-column block.
- It launches on every SM. At 20 rows or more behind the 256-CTA front, its pre-wait CTAs find no free SMs and the gain disappears.
- Its in-engine contribution was never isolated (see below).

**Applicability.**
- Problem sizes: verify or MTP steps with 8 rows per request or fewer. Time grows with the local pages, so long contexts keep the relative gain.
- Parallel configs: TP-independent; under DCP it scores only the rank's local pages.
- Concurrency: any.
- Other models: DSA indexers on Blackwell with heads x rows <= 256.
- To generalize: template on heads; use several Q blocks when rows x heads > 256; cap the grid to the SMs other kernels leave.

**Measured gain.** Microbenchmarks as above. In engine it was only measured inside a stack (with the pushed DCP merge and the KDA re-tile; GB300, TP8/DCP8, 6 rows per request, forced acceptance): -0.080 / -0.027 / -0.087 / -0.002 ms per step at 1-4 requests. GSM8K was 299/300 with real acceptance.

**Alternatives.**
- DeepGEMM `fp8_paged_mqa_logits` as is (SGLang's stock path). Pros: a maintained library, no nvcc at load. Cons: K streams twice at 5-8 rows; no staging before its producer ends.
- sgl-project/sgl-nvidia-mega#113 (merged on main): the index query L2-prefetches the logits' index-K pages after its PDL wait. Measured -24..-35 µs per round (TP16/DCP1, 128K, one request). Pros: keeps DeepGEMM; can combine with this. Cons: bounded by L2 capacity at long context.
- vLLM's IndexerScore: 7.7 µs in the reference capture; this kernel is at or below it.
- Upstream the per-request Q block and PDL staging into DeepGEMM.

**Is this the best approach?** The kernel is the fastest measured and bitwise. Long term, upstream its two changes into DeepGEMM and delete the vendored copy and the nvcc dependency. Delete the mma.sync scorer now. Also cap its grid where it starts beside the front.

#### IDX6. TP-shard the replicated MLA qkv-a projection and all-gather the latent from the GEMM epilogue

| | |
| --- | --- |
| Phase | target verify: MLA layers (input projection and its readers) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/latent_push.py` (`LatentPushGemm`, `PreparedLatentProjection`, `latent_tiles`), `sgl_nvidia_mega/kimi_k31/dsa/latent.py` (`LatentBox`, `LatentProjection`, `install`, `latent_reasons`, `LATENT_MAX_ROWS`), `sgl_nvidia_mega/kimi_k31/dsa/verify.py` (`BuiltSparseVerify._build_latent_box`), poll readers in `sgl_nvidia_mega/kimi_k31/sm103/k3/mla/query.py`, `sgl_nvidia_mega/kimi_k31/sm103/dsa/mailbox.py`, `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front.cuh`, `sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front_s.cuh`; `sgl_nvidia_mega/kimi_k31/verify_executor.py` |
| Default | on where it serves; switch: none (decided in code, the reason is logged when off) |
| Numerics | bitwise (the same split-K sum per column; a -0 output would be sent as +0) |
| Served shapes | 1-16 rows with a 64-row M-tile tactic (1-2 requests at 8 or 6 rows per request, 1-3 at 5 rows); DCP = TP > 1 (measured at TP8/DCP8; TP16/DCP16 built but not measured); NVLink multicast; GB300 |
| Depends on | IDX1; IDX2 / IDX3 (the polling fronts); the DCP q mailbox (DCP2); adjusts the experts' next-weights L2 prefetch (MOE6) |
| Trace | ARIA group M29; L14 (v15mk); original commits `77f9ca8ce4`, `b06b66259e`, `3d7e65a49d` |

**What it does.** The folded projection's 2112 qkv-a rows (q-LoRA 1536, compressed KV 512, rope 64) are identical on every TP rank. At TP8 that is 30 of the 55 MB the projection streams per layer. Here each rank computes only its share of the 33 qkv-a M tiles (TP8: 5, 4, ..., 4; TP16: 3, 2, ..., 2) plus its own gate / `wk` / `weights_proj` tiles: 2048 or 1984 rows instead of 3840.
- `LatentPushGemm` is the FlashInfer-derived SplitKGemm with its own warps and tactic. The CTA that owns a qkv-a tile stages it in shared memory and multicasts it with 16-byte `multimem.st` stores. They land in every rank's `LatentBox` (symmetric memory, 3 parities x rows x pitch) at the columns the replicated GEMM would write.
- The readers (the DCP mailbox's MLA query and the index front) poll those columns until no 32-bit word equals the sentinel 0x80000000 (the BF16 pair +0 / -0). They fault after the build's deadline.
- Protocol: layer L writes parity L % 3 and re-arms parity (L + 1) % 3, which belongs to layer L - 2 whose readers are done. Warp 3, otherwise idle in SplitKGemm, does the re-arm. Before pushing, warp 3 waits until row 0 of every tile of the previous parity has arrived. That proves every peer has re-armed this parity.

No kernel is added. The previous layer's routed-experts L2 prefetch is re-pointed at this rank's rows.

**Why it helps.** Each rank streams 25.7 MB less per MLA layer (617 MB less per step at TP8). At 16 rows or fewer the projection is bound by weight bandwidth, so it gets 3.4-4.5 µs shorter. The cost is one NVLink hop inside the epilogue and the readers' wait for the slowest peer. Chain microbenchmark (8 x GB300, 24 MLA layers, the projection then the front beside the MLA query, us per layer):

| rows | 6 | 12 | 16 | 24 |
| --- | --- | --- | --- | --- |
| replicated | 22.83 | 21.95 | 22.33 | 26.83 |
| sharded | 19.20 | 20.64 | 21.11 | 26.67 |

**Constraints and drawbacks.**
- Capped at 16 rows (a constant). Above it the readers' wait for the last peer eats the saving: no gain at 18-24 rows, 0.4-0.6 µs lost at 30-32.
- Uneven split: at TP8 rank 0 owns 5 tiles and the others 4, so rank 0 is the slowest by construction.
- It runs only when all of these hold: DCP = TP, the DCP q mailbox (its query is the polling reader), the folded projection, MLA layers a multiple of 3, and NVLink multicast. All ranks must agree (an all-reduce at build). If any is missing it is off and the reason is logged.
- The projection of layer L + 1 must start after layer L's completed. This holds today because the MLA query between them releases its dependents only after its PDL wait. Back-to-back pushes with no such kernel could race.
- A slow or failed peer stalls every rank until the deadline; then the rank faults (fail-stop).
- A symmetric box of about 369 KB per rank, built collectively at load.

**Applicability.**
- Problem sizes: small-M, weight-bound projections. At larger M, compute and peer skew dominate.
- Parallel configs: TP >= 2 inside one NVLink multicast domain (an NVL72 rack); not across InfiniBand. Only the current wiring, not the technique, needs DCP = TP.
- Concurrency: low batch, as with all of these at 16 rows or fewer.
- Other models: any MLA model that replicates q_a / kv_a (DeepSeek-V3-style, Kimi K2/K3). vLLM and SGLang both replicate it (vLLM with `disable_tp`). The same push-from-epilogue applies to any replicated small projection that every rank consumes.
- To generalize: give the box a TP group and a non-mailbox MLA query reader; measure the row cap per GPU and TP; balance the extra tile.

**Measured gain.** Decode-only ABBA vs the v14 build (GB300, TP8/DCP8, ~100k contexts, forced golden acceptance), this change alone. With 6 rows per request (5 drafted tokens): -0.131 ms per step at 1 request (-1.5% per token), -0.054 ms at 2. With 8 rows per request (7 drafted tokens): -0.119 ms at 1 request. Greedy outputs were bitwise at 1 request, and GSM8K-300 was 297-298/300. Projected c44 throughput +0.53%.

**Alternatives.**
- Replicate the rows (stock SGLang, vLLM, mega main). Pros: no cross-GPU wait. Cons: 30 MB per layer per rank of duplicate reads.
- Shard, then run a separate all-gather (NCCL / NVLS, or a symmetric-memory one-shot). Pros: library code. Cons: one more launch and a kernel boundary on the critical path, for a payload of at most 67 KB.
- FP8 or FP4 qkv-a weights. Pros: fewer bytes and no peer dependency. Cons: changes the arithmetic; the campaign's precision rules forbid it.
- L2-prefetch the projection's weights during the previous MoE (MOE6). Pros: hides the stream instead of removing it. Cons: only overlaps the bytes. It combines with sharding; this entry re-points that prefetch.

**Is this the best approach?** Yes at 1-16 rows on an NVL72-class system. It is bitwise, adds no kernel, and removes bytes instead of hiding them. The answer flips above 16 rows, without multicast, or when peer skew grows (multi-node TP, noisy neighbors). Before reuse, remove its coupling to the DCP mailbox.

#### IDX7. Build the sparse-verify step view in one launch

| | |
| --- | --- |
| Phase | target verify: step prep (head of the verify graph) |
| Code | `sgl_nvidia_mega/kimi_k31/verify_prep.py` (`prepare_sparse_verify_view`); SGLang caller `python/sglang/srt/kernel_plugins/nvidia/kimi_k31_verify_dsa_binding.py` (`_sparse_verify_view`) in sgl-project/sglang#54680 |
| Default | on when the installed plugin has it; switch: none (inputs outside the kernel's layout fall back to the torch ops) |
| Numerics | bitwise (integer copies and compares) |
| Served shapes | every sparse verify step with 16 rows per request or fewer (measured at 1-12 requests, 5/6/8 rows per request, DCP8); any GPU Triton supports |
| Depends on | sgl-project/sglang#54680 |
| Trace | PR-MAPPING row S20 (lever L4a); SGLang commit `0d3ec3b229` (from `ce5d97d265`), moved into the plugin in #141 |

**What it does.** Before its embedding, the verify graph builds four index tensors:
- the per-request KDA valid flags (slot >= 0);
- a request-major page table, one row per request taken from SGLang's q-repeated table;
- per-row score contexts (the sequence length copied over the rows of each request);
- under DCP, rank-local write slots (`slot // DCP` on the owner, else -1).

As torch ops that is about 17 one-CTA kernels. `prepare_sparse_verify_view` writes the same values with one Triton launch over a (requests, pages / 1024) grid. SGLang's binding calls it when the plugin provides it and runs the torch ops otherwise. sgl-project/sglang#54680 also passes the scratch-row select a callable mask, so nothing launches for it when stable rows are off.

**Why it helps.** Each tiny kernel costs about 1.5 µs of serialized graph-node time at the head of every replay. On one GB300 the prep takes 1.94-2.06 µs per verify instead of 25.7-26.7 µs.

**Constraints and drawbacks.**
- Layout checks (16 rows per request or fewer, int32 lengths, contiguous tables, int64 write slots under DCP); anything else takes the torch path.
- It re-implements SGLang's `localize_dcp_indices` at interleave 1. No `SGLANG_MIRRORS` digest guards that copy, and the plugin has no unit test for it.
- About 24 µs saved per verify is below the noise of a two-job step A/B.

**Applicability.**
- Problem sizes: all, until a request's row count exceeds the kernel's 16-row block.
- Parallel configs: DCP or not.
- Concurrency: all; the saving is per step.
- Other models: the view is specific to this binding. The lesson is general: collapse a graph's integer prep into one launch, or produce the needed layout in the attention backend's metadata.
- To generalize: add a mirror digest for the DCP localization and a unit test, or have SGLang's backend emit request-major tables.

**Measured gain.** Microbenchmark: 25.7-26.7 -> 1.94-2.06 µs per verify replay, bitwise in 18/18 cases. In engine (GB300, TP8/DCP8, forced acceptance) it was not resolved alone: the expected -0.024 ms per step is below the ±0.1 ms noise. Together with the KDA token-owned prologue at 6 rows per request it measured -0.102 to -0.117 ms at 2 requests (combined).

**Alternatives.**
- Keep the torch ops. Pros: no kernel. Cons: about 17 graph nodes and 26 µs per replay.
- Have SGLang's attention backend emit request-major metadata. Pros: no copy at all. Cons: a change to a shared backend.
- Fold the prep into the first megakernel kernel (the embedding). Pros: zero extra launches. Cons: couples the binding's view to a kernel.

**Is this the best approach?** Good enough. A single launch is near the floor for a separate kernel. Producing the view in the backend's metadata would be cleaner, but would touch shared SGLang code for a 2 µs gain.

#### IDX8. cp.async warp split-K for the 8-row-or-smaller verify projections (tried, not adopted)

| | |
| --- | --- |
| Phase | target verify: MLA and KDA layers (input projections) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/cpasync_splitk.cuh` (`r5c_cpasync_splitk`), `sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/cpasync_splitk.py` (`CpAsyncSplitK`), `sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/projection.py` (`PreparedProjection`, `CPASYNC_*`), `sgl_nvidia_mega/kimi_k31/k3/providers.py`, `sgl_nvidia_mega/kimi_k31/sm103/k3/attn_res/prepared.py` (`CPASYNC_COSCHEDULE`) |
| Default | off; switches: `SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK` (1, or 2 to co-schedule), `_CPASYNC_RING`, `_CPASYNC_L2PF`, `_CPASYNC_KDA_ROWS` (development A/B, to be removed). #141 plans to drop the path |
| Numerics | changes arithmetic: a different FP32 summation order from SplitKGemm (at most 1 BF16 ulp on 0.08-0.29% of outputs) |
| Served shapes | opt-in only: the MLA projection at 8 rows or fewer, the KDA in_proj at 5 rows or fewer (8 in mode 2); SM103, K = 7168. No adopted build or measured serving run had it on |
| Depends on | none |
| Trace | ARIA group M20; R5-C (v12mk-verify); original commits `4a81f7d16e`, `d85b5f19da`, `5e20386643`, `72e090785c` |

**What it does.** One persistent PDL kernel with one 512-thread CTA per SM. Each CTA owns a contiguous run of full-K output rows, so there is no cross-CTA reduction. Sixteen warps split K (BF16 `mma.sync` m16n8k16, FP32 accumulation) and sum their partials in warp order in shared memory, with one BF16 rounding. Before `griddepcontrol.wait`, each CTA stages up to 192 KB of its weights with cp.async (a ring of 4-6 x 32 KB) and L2-prefetches the rest; only the activations are read after the wait. CTAs placed on AttnRes's SMs take half a share. Mode 2 makes AttnRes prefer a 100% shared-memory carveout so every GEMM CTA can start beside it. It is the same tactic family as FlashInfer's, SGLang's and vLLM's CpAsyncWarpSplitK GEMM.

**Why it helps.** It was expected to. At 8 rows or fewer the projection is bound by weight bandwidth and starts only when AttnRes ends. Staging weights during AttnRes should take most of that load off the critical path. Microbenchmark after the producer ends (cold L2): MLA 9.3-10.2 -> 5.8-7.0 µs at 1-8 rows; KDA 12.8 -> 9.1-10.3 µs at 1-5 rows.

**Why it did not.** In serving the staging competes with AttnRes for HBM and SMs. AttnRes got 0.9 µs slower before MLA layers and 1.7 µs slower before KDA layers. The MLA projection ended 3.3 µs earlier, but the KDA in_proj stayed HBM-bound and ended only about 1 µs earlier. Step result, 1 request: +0.23 ms with 5 rows per request, +0.06 ms with 8 rows per request. Ring 4, no L2 prefetch, MLA only and mode 2 all stayed at +0.07 ms or worse.

**Constraints and drawbacks.**
- Not bitwise to SplitKGemm.
- SM103 and K = 7168 only.
- 192 KB of staging per SM collides with any co-running kernel's shared memory; mode 2 couples AttnRes's carveout to it.
- Four switches, and a path that no serving run uses (AGENTS.md: do not merge).

**Applicability.**
- Problem sizes: the kernel serves 8 rows or fewer.
- Parallel configs: TP-independent.
- Concurrency: low batch only.
- Other models: the lesson carries over. Pre-wait weight staging pays only when the producer leaves HBM and SMs idle, such as a peer wait, an all-reduce or a latency-bound reduction. Behind a bandwidth-bound producer it moves bytes instead of removing them.
- To generalize: measure the producer in engine with the staging on, not the GEMM alone.

**Measured gain.** A regression: +0.06 to +0.23 ms per step at 1 request. Setup: v12 build vs v11, GB300, TP8/DCP8, ~100k contexts, decode-only ABBA, forced acceptance. The microbenchmark gain was real (above).

**Alternatives.**
- SplitKGemm (the default tcgen05 split-K GEMM). Pros: bitwise to the old path; no staging. Cons: the weight stream stays on the critical path.
- Remove bytes instead: shard the MLA qkv-a (IDX6).
- Prefetch the next layer's weights into L2 during a phase with HBM headroom, as the routed experts do (MOE6).
- The library CpAsyncWarpSplitK (FlashInfer / SGLang / vLLM) without pre-wait staging. Pros: maintained code. Cons: not measured here.

**Is this the best approach?** No. Drop it, as the #141 follow-up plan says. Revisit only for a producer that leaves the memory system idle, and prove it with an in-engine trace of the producer.

### Target verify: sparse MLA attention under DCP

#### DCP1. Select the DCP top-k with one local push and one early exact merge

| | |
| --- | --- |
| Phase | target verify: MLA layers (DSA top-k selection under DCP) |
| Code | `sgl_nvidia_mega/kimi_k31/dsa/exchange.py` (`DcpTopKExchange`), `sgl_nvidia_mega/kimi_k31/sm103/dsa/topk_exchange.cuh` (`local_topk_push_kernel`, `exchange_merge_kernel`), `sgl_nvidia_mega/kimi_k31/sm103/dsa/topk_exchange.py` (`dcp_topk_exchange`), `sgl_nvidia_mega/kimi_k31/dsa/verify.py` (`VerifySelection.run`, `BuiltSparseVerify._build_exchange`) |
| Default | on; switch: none (built at load when the setup allows it; otherwise SGLang's chain runs and rank 0 logs every reason once) |
| Numerics | reduction order only: every row selects the same key set and count as SGLang's chain (0 of 3,984,912 recorded serving rows differed); the order of a row's keys changes, so the sparse core accumulates the same keys in another order |
| Served shapes | DCP 8 or 16 inside one NVLink clique with multicast; top-k 2048; contexts up to 2^24 - 1 tokens; 1-64 verify rows (5, 6 or 8 rows per request); GB300. Measured at TP8/DCP8 |
| Depends on | none (adapted from radixark/sglang-k31#307, a private repository, whose design follows vLLM's `IndexerLocalTopk` and `ExchangeMerge`) |
| Trace | ARIA group M05 (R2-C); original commits `2922365135` |

**What it does.** Under DCP, token p lives on rank p % DCP, so each rank scores only its own index keys. SGLang's chain then ran three kernels per DSA layer:
- one computed each row's full local top-2048;
- `DcpTopKMerge` multicast each rank's best 384 and selected the global top-2048 with a certificate;
- a localize kernel kept this rank's keys as local KV rows plus a count.

Now two PDL kernels run. The push kernel (one 1024-thread CTA per row) selects only the local top-384 from the FP32 logits. It multicasts the tagged entries into every rank's symmetric slot. The merge kernel (one CTA per row) launches while the push still runs. It polls the entries, picks the 2048th key, checks the certificate, and writes this rank's local KV rows and count. If the certificate fails (a rank may hold more of the top-2048 than it sent), that rank computes its full local top-2048 inside the merge, and all ranks select again over the union. Unlike radixark/sglang-k31#307, -0 maps to +0 in the order key (SGLang's tie key), and a peer wait traps after the build deadline.

**Why it helps.** Three kernels and a per-row block-table copy become two overlapped kernels, and each row computes a top-384 instead of a top-2048. The selection also stops waiting for the query all-gather. The stock path needed that wait so every rank issued group collectives in the same order; the exchange issues none. In a CUDA graph replay at ~100k context, the selection took 15.1-16.2 µs per layer against 21.9-24.6 µs for SGLang's chain at 5-40 rows (slowest rank). That is about 0.16-0.2 ms per verify step.

**Constraints and drawbacks.**
- It needs DCP 8 or 16 (one warp group per rank in the merge), top-k 2048, 24-bit positions, and one NVLink clique with multicast. The ranks agree on the decision at build.
- The 384 candidates per rank are SGLang's constant. In serving, 224 of 1.69M rows (5-row blocks) and 1,765 of 2.30M rows (8-row blocks) took the slower exact fallback.
- One symmetric buffer serves all layers: one call at a time, with the same rows in the same order on every rank. At DCP8 and 64 rows it takes 5.3 MB symmetric plus 8.4 MB scratch per rank.
- A late peer makes the rank trap (fail-stop). About 1,000 lines of CUDA come from a private repository.

**Applicability.**
- Problem sizes: any row count up to `max_rows`, and contexts up to 16.7M tokens.
- Parallel configs: DCP 8 or 16 with any TP (DCP = TP is not needed). Decode only.
- Concurrency: one CTA per row in each kernel.
- Other models: any DSA model with token-interleaved DCP and top-2048, plain decode included.
- To generalize: other DCP sizes need a new warp-to-rank map and candidate count (SGLang uses 1280 at DCP2 and 640 at DCP4). Another top-k needs a new template instance. At DCP16 the expected share is 128 keys, and mega main's 16-rank split merge saved about 1.5 µs per layer by cutting 384 candidates to 256. Sweep that here.

**Measured gain.** GB300, TP8/DCP8, ~100k-token prompts, forced acceptance (`SGLANG_SIMULATE_ACC_LEN`), no Dynamo. Alone (2 samples per arm, p50 step):
- 5 verify rows per request (4 drafted tokens): -0.13 / -0.26 / -0.53 / -0.13 ms at 1 / 2 / 4 / 8 requests.
- 8 rows per request (7 drafted tokens): -0.11 / -0.21 / -0.28 / -0.65 ms.
- Combined with DCP2 (3 node pairs, 22 samples per arm, 5-row blocks): -0.28 / -0.46 ms p50 at 1 / 4 requests.

Greedy probes stayed 8/8 identical.

**Alternatives.**
- SGLang's chain: upstream and needs no extra code. But it costs 3-4 launches and a full local top-2048 per row, and its merge is ordered after the query gather.
- SGLang's `DcpFusedTopK` (sgl-project/sglang#48895, opt-in): one kernel selects, exchanges and merges, saving a launch. It needs DCP8, page size 64 and at most one SM count of rows. It does not order ties at the threshold by position, so sets can differ at ties. Not measured against this path.
- A candidate all-gather (NCCL or symmetric memory), then a paged top-k (SGLang's generic fallback): works for any DCP size, but needs many launches and an ordered group collective.
- No DCP (sgl-project/sgl-nvidia-mega#149): no cross-rank selection, but full KV per rank and the whole context scored on every rank. Long contexts then need main's context-split indexer (sgl-project/sgl-nvidia-mega#112), which uses the same candidates-then-merge pattern.

**Is this the best approach?** Yes for DCP 8 or 16 in one NVLink domain. It selects the stock set exactly and issues no collective. The campaign's per-phase analysis (6 rows per request, 1-10 requests) puts this phase level with vLLM (-139 to +20 µs per step) but still 2.5-2.7x above its speed-of-light estimate (401-492 against 149-189 µs per step). Next steps: one kernel for the whole selection that keeps the stock tie order, and fewer candidates at DCP16.

#### DCP2. Exchange the query and the head partials through NVLink mailboxes instead of collectives

| | |
| --- | --- |
| Phase | target verify: MLA layers (DCP query gather and head merge) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/dsa/mailbox.py` (`DcpQueryBox`, `create_box`, `MailboxMlaQuery`, `QueryWait`, `DcpSparseValue`, `MailboxDcp`), `sgl_nvidia_mega/kimi_k31/dsa/verify.py` (`PreparedSparseVerifyMla._run_mailbox`, `BuiltSparseVerify._build_dcp_box`) |
| Default | on; switch: none (built at load when the setup allows it; otherwise the query all-gather and SGLang's all-to-all reduce run, and every reason is logged once) |
| Numerics | bitwise against the stock DCP path (query all-gather, trtllm-gen core with zero-KV fixup, SGLang's all-to-all LSE reduce, MlaValue): 0 differing elements over 4.0M serving rows |
| Served shapes | DCP = TP (8 or 16); DCP x heads per rank <= 128 (96 for K3.1); up to 64 verify rows; NVLink multicast; GB300. Measured at TP8/DCP8 |
| Depends on | none (works with either top-k selection; ported from radixark/sglang-k31#307, after vLLM's `QueryWait` and `DcpValue`) |
| Trace | ARIA group M05 (R2-C); original commits `66feaec4ee` |

**What it does.** Under DCP every rank runs the sparse core for all 96 heads over its own keys, so it needs every rank's query. Each head owner then needs every rank's partial row and LSE. Before, each MLA layer ran a multicast query all-gather with entry and exit barriers, the trtllm-gen core, and a zero-KV fixup. Then came SGLang's all-to-all LSE reduce (pack, FlashInfer MNNVL all-to-all, Triton combine) and MlaValue. Now:
- `MailboxMlaQuery` (MlaQuery's arithmetic) multicasts each CTA's FP8 query bytes into every rank's q mailbox.
- `QueryWait` (up to 32 CTAs) polls until all bytes have landed. The core reads the mailbox in place.
- `DcpSparseValue` pushes each partial row and LSE to its head owner with peer stores and re-arms the q mailbox. It then merges the owner's heads and applies W_UV and the gate.

The mailboxes are Lamport-style. The payload signals its own arrival against a sentinel the sender never writes (FP8 0xFF, a BF16 (+0, -0) pair, one NaN pattern), and the reader re-arms it. Parity alternates by layer. A row with no local key sends only an "empty" LSE, which replaces the fixup. The merge copies the Triton combine's PTX instruction for instruction (`ex2.approx.ftz`, add and fma in rank order, `div.full` by max(sum, 1)), so the output is bitwise. radixark/sglang-k31#307 multiplied by a reciprocal, which does not match.

**Why it helps.** Each layer loses a query all-gather, an all-to-all, and the pack, fixup and combine launches, along with their barriers. With DCP1, standalone collective and merge launches per verify step fall from 75 to 3 (195 to 3 counting the helper kernels), and none is left in the MLA layers. A rank waits only for the data it reads, not at a barrier for the slowest rank. With DCP1, the exclusive time of the DCP and top-k work per step fell from 1.01 to 0.73 ms at 1 request and from 1.28 to 0.86 ms at 4. At 4 requests, exclusive collective time fell from 0.47 to 0.04 ms.

**Constraints and drawbacks.**
- DCP must equal TP, because a rank owns exactly its TP heads in the merge. DCP x heads must be <= 128 (the core's padded heads), rows <= 64, and multicast is required.
- Memory per rank: 22 MB symmetric (q and partials) and an 8.4 MB local core output.
- Each rank pushes rows x 96 heads x 1 KB of BF16 partials per layer: 2.0 MB at 20 rows, 6.3 MB at 64.
- Polls trap at the deadline. Bitwise parity lasts only while SGLang's Triton combine is unchanged. K3.1's sigmoid output gate is built in.

**Applicability.**
- Problem sizes: up to `CAP` rows (8 x the widest 8-row batch); memory grows linearly with it.
- Parallel configs: DCP = TP, one NVLink domain, decode.
- Concurrency: merge CTAs per (head, 16 rows), plus push-only CTAs that spread the stores.
- Other models: any MLA model under DCP with DCP x heads <= 128.
- To generalize: map heads to owners inside the DCP group (to allow DCP < TP), make the gate optional, and size `CAP` from the verify contract.

**Measured gain.** Same setup as DCP1. On top of DCP1 (one node pair, 6 samples per arm at 1 and 4 requests), 5-row blocks, p50 step: -0.12 / -0.32 / -0.10 / -0.30 ms at 1 / 2 / 4 / 8 requests. Same-node nsys: the verify critical path dropped 0.22 / 0.19 ms at 1 / 4 requests, and the attention plus DCP stage went from 30.5 / 37.7 to 24.2-26.7 / 32.7-33.2 µs per layer.

**Alternatives.**
- Query all-gather plus SGLang's `a2a`, `fi_a2a` or `ag_rs` LSE reduce (the previous path): general, and it works for DCP != TP. But it needs separate launches and barriers, in a fixed order across streams.
- SGLang's V pre-projection plus push-combine (sgl-project/sglang#48740, on by default for K3.1): each rank applies W_UV for all 96 heads, and one kernel pushes 128-wide partials and combines them. It sends 4x fewer bytes. But each rank reads every head's W_UV (12.6 MB instead of 1.6 MB per layer at TP8), and the result is not bitwise. Not measured against this path.
- NCCL or NVLS collectives: portable, but each needs a launch and a barrier, and they cannot be fused into the core's epilogue (DCP4 relies on that).
- No DCP: no exchange, but full KV per rank.

**Is this the best approach?** Yes for DCP = TP in one NVLink domain up to 64 rows. It is bitwise, leaves no collective in the MLA layers, and is what DCP4 pushes into. The answer flips at wider steps, where 6+ MB of partials per rank per layer could favor a V-pre-projected push. It also flips for DCP != TP or groups that span NVLink domains.

#### DCP3. Size trtllm-gen's KV split from the rank's share of the top-k

| | |
| --- | --- |
| Phase | target verify: MLA layers (DCP sparse core, trtllm-gen fallback) |
| Code | `sgl_nvidia_mega/kimi_k31/dsa/mla.py` (`cp_split_window`, `CpSparseMla`), `sgl_nvidia_mega/kimi_k31/sm103/dsa/mailbox.py` (`MailboxDcp.core`, trtllm-gen branch) |
| Default | on wherever the trtllm-gen DCP core runs; switch: none |
| Numerics | changes arithmetic (tolerance-equal): same precision, but the split changes the P anchor and the summation order, and the BF16 split partials and their reduction disappear. In serving: output relative-L2 1.0-1.4e-3 against the former core, LSE within 1.9e-6. Bitwise at 40 rows, where the stock path already ran one split |
| Served shapes | any DCP size with the trtllm-gen core. In #141 it runs only where DCP4 cannot (no multicast, or heads or rows outside DCP4's limits); every measured setup after DCP4 runs DCP4 instead |
| Depends on | none |
| Trace | ARIA group M06 (R3-B); original commits `c7df214a38` |

**What it does.** trtllm-gen sizes a token-sparse row's KV split from `max_seq_len` alone: up to min(8, SMs / CTAs) splits of 256 keys per row, then a separate `fmhaReduction` kernel. The DCP core passed the model context (about 1.04M tokens). A DCP8 rank holds only about 256 keys of a row's top-2048, all in the first split, so the other splits walked nothing and only added the reduction. The core now passes `max_seq_len = ceil(top_k / DCP)` (256 at DCP8, 128 at DCP16): one CTA pair per row and no reduction. It bounds nothing else; every row still reads all of its keys, up to 2048.

**Why it helps.** It removes the reduction kernel (3.9 µs at 1 request and 8.5 µs at 4 requests per MLA layer, 5-row blocks) and the empty CTAs. The decode alone in a CUDA graph took 8.1 / 9.9 / 10.1 / 10.3 µs at 5 / 10 / 20 / 40 rows, against 11.0 / 12.3 / 15.6 / 10.2 µs with the stock split.

**Constraints and drawbacks.**
- A rank that holds far more than top_k / DCP keys of a row runs them serially in one CTA pair: correct, but slower for that row.
- It relies on trtllm-gen's internal split rule (FlashInfer `computeCtaAndClusterConfig`), so a FlashInfer change can remove the benefit silently.
- Not bitwise with the stock core below 40 rows.

**Applicability.**
- Problem sizes: any. The win is largest at few rows, where the stock rule picks the most splits.
- Parallel configs: any DCP > 1 with token-interleaved, compacted keys. The SGLang main checked here passes the batch's `max_seq_len_k` to its stock DCP sparse core, so the same one-line change appears to apply there (not measured).
- Concurrency and other models: any DSA model on trtllm-gen sparse MLA under DCP (DeepSeek-V3.2, GLM-5.x).
- To generalize: nothing beyond passing the share. A FlashInfer argument for "keys per row", separate from `max_seq_len`, would make the intent explicit.

**Measured gain.** Alone on top of DCP2 (TP8/DCP8, ~100k context, forced acceptance; one job each, noise ±0.1-0.2 ms), p50 step. With 5-row blocks: -0.09 / +0.01 / -0.21 / +0.06 ms at 1 / 2 / 4 / 8 requests (8 requests = 40 rows, where nothing changes). With 8-row blocks: -0.18 / -0.06 / -0.28 / +0.06 ms. Same-node nsys: the attention plus DCP stage dropped 99 / 157 µs per step at 1 / 4 requests (to 20.4 / 26.7 µs per layer).

**Alternatives.**
- DCP4's pushing decode: replaces this core at every served width, so this entry only matters for fallbacks.
- Keep the stock split: no change, and it pays the reduction.
- Size the split from each row's real key count: the counts live on the GPU while the grid is fixed on the host (and in the CUDA graph), so this would need a split choice made on the device.

**Is this the best approach?** Yes. For a trtllm-gen DCP core it is a one-line fix with no new kernel, and it should go to SGLang's stock DCP call as well. It is only slower for heavily skewed rows, which stay correct.

#### DCP4. Run the DCP sparse attention as a tensor-core decode that pushes its rows to the head owners

| | |
| --- | --- |
| Phase | target verify: MLA layers (DCP sparse core) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/dsa/tcs_decode.py` (`TcsDecode`, `TcsDecodePair`, `tcs_plan`, `compile_tcs`), `sgl_nvidia_mega/kimi_k31/sm103/dsa/mailbox.py` (`MailboxDcp.prepare`, `MailboxDcp.core`, `DcpSparseValue` with `pushed=True`) |
| Default | on; switch: none (picked per width at build and logged once per width) |
| Numerics | changes arithmetic (tolerance-equal, not bitwise): same precision as trtllm-gen (E4M3 Q/K/V/P, FP32 logits and accumulation, one BF16 rounding, FP32 base-2 LSE), but the keys split over the cluster's CTAs with an FP32 merge, so P anchors, sum order and rounding points differ. In serving: output relative-L2 3.0-4.7e-3 against the one-split trtllm-gen core, LSE within 3.1e-5. Greedy outputs diverge after 16-266 characters on 6-7 of 8 probes; GSM8K-50 49-50/50 and acceptance length unchanged |
| Served shapes | 96 gathered heads (DCP x heads per rank: TP8/DCP8 x 12, TP16/DCP16 x 6), at most 16 owners; `TcsDecode` up to SMs / 4 rows (38 on GB300's 152 SMs), `TcsDecodePair` up to SMs / 2 rows (76), which covers every 1-64-row verify width; tcgen05 GPUs (SM100, SM103). Measured at TP8/DCP8 |
| Depends on | DCP2 (the mailboxes it pushes into); DCP3 for the fallback core |
| Trace | ARIA group M06 (R3-B); original commits `4e557ed790`, `33e4609ce8` |

**What it does.** `TcsDecode` is ported verbatim from vLLM's specialized K3.1 decode (`cutedsl/dsa/attn_sparse.py`). It runs one cluster of 4 CTAs per verify row, one CTA per SM:
- Each CTA takes a quarter of the row's local keys (96 per pass) and 128 latent columns.
- It computes QK^T on tcgen05 into tensor memory (a 128-row MMA with 96 real heads) and quantizes P to E4M3 at 448 of its maximum.
- It swaps P, maxima and sums with the other CTAs over distributed shared memory and accumulates P·V for its columns. The partials merge in FP32.

The epilogue pushes the merged BF16 rows and base-2 LSEs straight into the head owners' mailboxes (DCP2) and re-arms the q mailbox rows it read. The kernel reads nothing before its PDL wait and releases its dependent right after it. `DcpSparseValue` therefore only merges, and it loads W_UV during the decode. `TcsDecodePair` uses 2 CTAs per row: 256 columns and up to 160 keys each per pass, one shared P anchor, and one tensor-memory accumulator. `tcs_plan` picks `TcsDecode` while 4 x rows fit one wave, then the pair while 2 x rows fit, and otherwise the trtllm-gen core.

**Why it helps.** After DCP3, each layer ran the trtllm-gen core, `ComputeLSEFromMD`, and `DcpSparseValue`. That last kernel started only after the core and first pushed the core's rows (10.9 / 14.9 µs at 1 / 4 requests). Pushing from the epilogue removes that pass and starts the merge under the decode. The decode itself is not faster: 9.4-9.8 µs at 5-20 rows against 8.1-10.1 µs for the one-split trtllm-gen core. The pair takes 11.3 / 11.5 µs at 40 / 64 rows against 10.3 µs at 40. The gain comes from the fused push and the overlap. Stage per layer at 1 / 4 requests: 20.4 / 26.7 µs after DCP3, 16.5 / 22.2 µs with this entry, 16.6 / 17.5 µs with DCP5. vLLM, running the same kernel, takes 15.8 / 17.1 µs.

**Constraints and drawbacks.**
- It needs exactly 96 gathered heads (asserted; the shared-memory layout is sized for them) and at most 16 owners.
- One CTA per SM (about 204 / 220 KB of shared memory), in one wave. Two waves are slow: 40 rows of `TcsDecode` took 18.0 µs against 10.3 µs. Past 76 rows the trtllm-gen core runs.
- tcgen05 and clusters: SM100 and SM103 only.
- Not bitwise; greedy outputs change.
- About 1,260 lines of CuTe DSL are copied from a vLLM image build, so upstream fixes do not flow in. Compiling takes about 1.2 s per width at load.

**Applicability.**
- Problem sizes: any local key count (several passes, with the anchor carried at the running maximum); one wave caps the rows.
- Parallel configs: DCP = TP with DCP x heads = 96, which for K3.1 means TP8/DCP8 or TP16/DCP16.
- Concurrency: every served width (up to 12 requests x 5 rows, or 8 x 8) fits one wave of pairs.
- Other models: only with 96 gathered heads as written; DeepSeek-V3's 128 heads would need a new layout.
- To generalize: make the head count a parameter of the layout, and add a one-CTA-per-row variant for more than 76 rows.

**Measured gain.** TP8/DCP8, ~100k context, forced acceptance, p50 step, one job each unless noted:
- `TcsDecode` on top of DCP3, 5-row blocks: -0.16 / -0.16 / -0.02 ms at 1 / 2 / 4 requests.
- The pair: -0.15 ms at 8 requests x 5 rows, -0.41 ms at 8 x 8 rows.
- DCP3, DCP4 and DCP5's first commit together, against DCP2 (3 node pairs, 18 samples per arm): with 5-row blocks, -0.21 / -0.23 / -0.38 / -0.15 ms at 1 / 2 / 4 / 8 requests; with 8-row blocks (2 node pairs), -0.20 / -0.23 / -0.23 / -0.05 ms.

**Alternatives.**
- trtllm-gen sparse MLA with DCP3 and a separate push and merge: a library kernel with no kernel code to own. But the stage stays at 20.4 / 26.7 µs, and its prebuilt kernels cannot take a push epilogue.
- Fold the merge and W_UV into the decode's epilogue: rejected. The decode would wait on all ranks inside it, and each row's cluster would need all 12 heads' W_UV (about 1.5 MB).
- Mega main's `SparseMla6` plus `MlaValueFold` (sgl-project/sgl-nvidia-mega#149): a split-K core at the real head count whose partials fold into the value kernel. It is built for DCP1, where it saves padding 6 heads to 16. Under DCP a rank runs 96 heads, so that saving shrinks, and it would still need a push epilogue.
- No DCP: no exchange, but full KV per rank.

**Is this the best approach?** Yes up to 76 rows on GB300 with 96 gathered heads. It is within 0.4-0.8 µs per layer of vLLM. The campaign's per-phase analysis puts attention, DCP value and o-proj level with vLLM, at 1.4-1.6x the speed-of-light estimate (439-778 against 268-557 µs per step). The answer flips past one wave of pairs, where a one-CTA-per-row pushing core is needed. It also flips where bitwise parity with stock is required; then trtllm-gen with DCP3 is the choice.

#### DCP5. Spread the pushed DCP merge over more CTAs and release the o-proj early, per verify width

| | |
| --- | --- |
| Phase | target verify: MLA layers (DCP head merge, W_UV and gate) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/dsa/mailbox.py` (`merge_rows`, `PUSHED_MERGE`, `pushed_merge`, `DcpSparseValue`) |
| Default | on; switch: none (a per-width table, and a rule elsewhere) |
| Numerics | bitwise: a row's merge, W_UV and gate are the same operations in whichever CTA takes it, and the early trigger only moves when the dependent may launch. Checked bitwise at every table width |
| Served shapes | after a pushing decode (DCP4). The table covers 12 heads per rank (TP8/DCP8) at 1-12 requests x 5 rows, 1-10 x 6 rows and 1-8 x 8 rows; TP16/DCP16 (6 heads) and other widths use `merge_rows` without the early trigger; GB300 |
| Depends on | DCP4 |
| Trace | ARIA group M24 (v12mk-r2-stack, DCP merge half) and the merge-table part of M23; original commits `8fd4901608`, `003f2d6183`, `fd8ec8170d` |

**What it does.** After DCP4 the merge kernel only merges, but it kept one 512-thread CTA per (head, 16 rows); at 20 rows a CTA merged two 8-row halves in turn. `8fd4901608` gives each CTA R rows instead: the smallest of 2, 4 and 8 whose grid leaves a sixth of the SMs for the o-proj launched under it (vLLM's `DcpValue` also merges 2-4 rows per CTA). `003f2d6183` replaces that rule with a per-width table of (R, early), chosen in a chain microbenchmark that includes the o-proj producer after the merge. "Early" means the merge calls `griddepcontrol.launch_dependents` before its own `griddepcontrol.wait`. The o-proj then launches and stages its weights under the decode wherever its CTAs fit. This is safe because it reads the merge output only after its own wait. Full 8-row CTAs win at most widths because they leave SMs to the o-proj; 2- or 4-row CTAs win where the decode leaves few SMs free. `fd8ec8170d` adds the widths with 6 rows per request.

**Why it helps.** The merge tail after the decode fell from 7.4 to 5.6 µs at 20 rows. Per MLA layer, from the decode's start to the o-proj's end (one GPU, L2 flushed):

| Rows | Before (µs) | After (µs) |
| --- | --- | --- |
| 5 | 20.3 | 19.2 |
| 20 | 23.7 | 21.3 |
| 40 | 25.5 | 24.1 |
| 64 | 27.9 | 24.6 |

That is 1.0-3.4 µs per layer. The table entries for 6-row blocks beat the rule by 0.06-1.28 µs.

**Constraints and drawbacks.**
- The table was tuned on one GPU with the other 7 ranks' partials prefilled, so it models no cross-rank arrival skew.
- It is specific to 152 SMs, 12 heads per rank and the current o-proj kernel. Another GPU, TP16 or a new o-proj needs a new sweep.
- The rule alone can lose: it was 0.5 / 0.2 µs slower than 16-row CTAs at 8 / 16 rows.
- The early trigger requires that the dependent touch the output only after its wait.
- A code comment carries per-width timing history, which the repo rules ask to move to the PR.

**Applicability.**
- Problem sizes and concurrency: the table covers the served widths; other widths fall back to the rule.
- Parallel configs: TP8/DCP8 uses the table; TP16/DCP16 uses the rule.
- Other models: the method is general for any PDL chain: sweep a consumer's CTA granularity and trigger point in a benchmark that includes the next kernel. The table itself does not transfer.
- To generalize: sweep at load per (SMs, heads, width) or fit a cost model, and include remote arrival skew in the benchmark.

**Measured gain.** Not resolved at step level. In an interleaved A/B against the build without it (bundled with a bitwise KDA re-tile; 2 jobs per block size, ~100k context, forced acceptance), all deltas were within the ±0.1-0.2 ms job noise:
- 5-row blocks: +0.002 / +0.003 / -0.022 / -0.064 ms at 1 / 2 / 4 / 8 requests.
- 8-row blocks: +0.021 / -0.127 / +0.026 / -0.038 ms.
- The first commit alone, 5-row blocks: -0.02 / -0.07 / -0.00 / +0.08 ms.

In nsys at 4 requests the first commit cut the merge tail from 10.4 to 5.8 µs. But the o-proj then hid less of its weight preload (+1.9 µs per layer), and the early trigger was added to recover that. The microbenchmark projects -0.03 to -0.08 ms per step.

**Alternatives.**
- 16-row CTAs (before): simplest, but with a longer serial merge tail.
- vLLM's `DcpValue` tactic (128-thread row slots that poll all sources at once): best only at 5-10 rows (up to 0.4 µs), and worse above about 25 rows.
- Start merging as soon as each source lands, with one poll for LSE and partial. A later campaign task measured -3.4 to -4.5 µs per layer at 24-32 rows under late remote arrival, and -0.09 ms per step at 3 requests, but +0.01 / +0.03 ms at 1 / 2 requests. Not in #141.
- Tune at load instead of keeping a hand-made table.

**Is this the best approach?** Not clearly. It is bitwise and costs nothing, but its kernel-level gain did not show in the measured step. Keep the table as a constant. Spend further effort on the early merge start from 18 rows and on a load-time sweep, not on extending this table by hand.

### Target verify: KDA layers and the KDA commit

#### KDA1. Keep the KDA ReplaySSM records in FP32 through the verify and the commit

| | |
| --- | --- |
| Phase | target verify: KDA layers (record writes) / DFlash round: KDA commit (record reads) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/kda/kernel.py` (`KdaSplit`), `sgl_nvidia_mega/kimi_k31/sm103/k3/kda/verify.py` (`RECORD_DTYPES`, `ring_reasons`, `PreparedKdaVerify.cache_reasons`), `sgl_nvidia_mega/kimi_k31/sm103/draft/commit.py` (`KdaCommit`, `RECORD_BYTES`, `kda_commit_serves`), `sgl_nvidia_mega/kimi_k31/verify_spec.py` (`BuiltK31Verify._log_records`) |
| Default | on: follows the record dtype SGLang's pool declares (BF16 or FP32); switch: none |
| Numerics | bitwise: at both dtypes the records equal SGLang's nv_cutedsl verify records and the commit equals SGLang's Triton fold. FP32 vs BF16 records is SGLang's precision choice |
| Served shapes | every served verify width (5, 6 or 8 rows per request, 5 to 64 rows); TP8 or TP16, with or without DCP; GB300. The commit folds at most 8 steps per request |
| Depends on | sgl-project/sglang#54648 (open: allocate the raw k/v records in the SSM state dtype); SGLang's `--enable-linear-replayssm-spec` |
| Trace | ARIA group M01 (H13); original commit `26398f6beb` |

**What it does.** With ReplaySSM spec rings, the verify stores each drafted step's raw inputs (raw k, raw v, the per-key log decay and beta) in a small per-slot ring. After the accept, the commit replays the accepted steps into the FP32 checkpoint. The megakernel verify (`KdaSplit`) and commit (`KdaCommit`) required BF16 raw k/v records and refused FP32. Now both read the dtype from SGLang's pool. The verify casts each FP32 conv/SiLU value to the ring's element type. The commit compiles an FP32 or a BF16 load path (`RECORD_BYTES` is part of the compile key). A pool that fits neither fails start-up with every reason listed (`ring_reasons`).

**Why it helps.** The verify's recurrence runs on FP32 conv outputs; with BF16 records the commit replays rounded k and v, so the committed state is not the one that produced the accepted tokens. The campaign required FP32 KDA state and records, which before this change meant SGLang's stock path. The cost is small: per head and layer the verify reads a 64 KB FP32 state, and FP32 records for 8 steps add about 4 KB.

**Constraints and drawbacks.**
- Raw k and v share one dtype; g and beta are FP32; the rings need packed inner axes.
- FP32 doubles the raw k/v ring memory: about 3.4 MB more per request slot per TP8 rank at ring length 8 (computed, not measured), next to about 54 MB of FP32 state per slot.
- SGLang main allocates BF16 records until sgl-project/sglang#54648 lands; that PR keeps `SGLANG_OPT_KDA_REPLAYSSM_CONV_DTYPE_RECORDS=1` as an opt-out.
- The commit folds at most 8 steps (`STEPS = 8`); longer blocks keep SGLang's commit.

**Applicability.**
- Problem sizes: independent of rows, requests and context length.
- Parallel configs: TP8 and TP16, any DCP (KDA state is not sharded by DCP), PD decode role.
- Concurrency: any; per-slot memory grows as above.
- Other models: Kimi K3 (`sgl_nvidia_mega/kimi_k3`) directly; GDN models (Qwen3.5) keep the same kind of records.
- To generalize: keep the dtype in the compile key; raise `STEPS` for blocks above 8 rows.

**Measured gain.** No cost: step time with FP32 records was within -0.2..+0.3% of BF16 records at 5 and 8 rows per request and 1, 4 and 8 requests (two GB300 nodes, TP8/DCP8, forced acceptance, same-node pairs). Kernels: verify within ±0.4%, commit over 69 layers +0.2..+0.9%. What it enabled: the megakernel verify with FP32 records was 14.6/8.9/4.5% faster than SGLang's stock step at 8 rows per request and 1/4/8 requests; that is the whole megakernel, not this change.

**Alternatives.**
- BF16 records (SGLang main today): half the ring memory. Cons: the replay is exact only if the verify rounds conv outputs to BF16 first, as SGLang's Triton `fused_kda_conv_gating_verify` does; the nv_cutedsl verify and the megakernel do not.
- Full per-step state snapshots (SGLang's `intermediate_ssm`): no replay. Cons: a 64 KB FP32 state per head per drafted token, against about 1.5 KB of FP32 records, which caps concurrency.
- Store normalized k and decays instead of raw values: the commit skips the norm and exp. Cons: no longer a bitwise clone of SGLang's fold.

**Is this the best approach?** Yes, for any verify that keeps FP32 conv outputs in its recurrence: FP32 records replay exactly what the verify computed, at no measurable cost. BF16 records win when ring memory limits the request slots, or when the verify rounds to BF16 anyway.

#### KDA2. Build every row-sized resource for one 64-row verify envelope

| | |
| --- | --- |
| Phase | target verify: every layer (row-sized buffers and tactic tables) / DFlash round: which verify graph runs |
| Code | `sgl_nvidia_mega/kimi_k31/verify_contract.py` (`MAX_VERIFY_ROWS`, `SERVED_BLOCKS`, `served_request_batches`), `sgl_nvidia_mega/kimi_k31/verify_spec.py` (`config_disable_reasons`), `sgl_nvidia_mega/kimi_k31/sm103/dsa/mailbox.py` (`CAP`), `sgl_nvidia_mega/kimi_k31/dsa/mla.py` (`_CP_MAX_ROWS`), `sgl_nvidia_mega/kimi_k31/sm103/k3/oproj/prepared.py` (`OprojMailbox`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/tail_runtime.py` (`CAP`) |
| Default | on; switch: none |
| Numerics | bitwise (no kernel change; new widths run the tactics the tables already define) |
| Served shapes | 8 rows per request (7 drafted tokens) at 1-8 requests, 6 rows (5 drafted) at 1-10, 5 rows (4 drafted) at 1-12; 16 rows at 1 request (legacy). TP8/DCP8, TP16/DCP16 or no DCP; GB300 |
| Depends on | KDA3, KDA4 (KDA schedules at the new widths); sgl-project/sglang#53421 (merged: SGLang replays its own verify graph for batches the megakernel does not serve) |
| Trace | ARIA groups M16 (coverage part, P1) and M23 (coverage part); original commits `fd4ace23eb`, `f30c1ba5a9`, `6f1250bc4a` |

**What it does.** One constant, `MAX_VERIFY_ROWS = 64`, sets the depth of every row-sized resource: the DCP q mailbox, the sparse-attention workspace, the o-projection and MoE mailboxes, the claimed routed-expert engine and the projection tactic tables. The contract serves 1 to floor(64 / rows per request) requests per block. Before, every block stopped at 8 requests, so the 5-row block stopped at 40 rows and rounds with 9-12 requests ran SGLang's verify eagerly. The 6-row block needed only the contract and the spec's admission. Outside the envelope (for example 9 requests at 8 rows), the megakernel declines and SGLang replays its own captured verify graph inside the DFlash round.

**Why it helps.** The resources were already 64 rows deep for 8 requests at 8 rows, and every tactic table was continuous over 1-64 rows. So 45-60-row widths ran with no new kernel code, and 9-12 requests left the eager cliff.

**Constraints and drawbacks.**
- 64 is a hard kernel limit: the claimed expert engine needs about 231.8 of 232.4 KB of shared memory at 64 rows and stores a token's rank in 6 bits; the o-projection box is `[2, TP, 64, 7168]`; shared-expert and projection tables stop at 64.
- The 8-row block stops at 8 requests.
- A width without a table entry silently takes a fallback. For the 6-row block, the KDA schedules, DCP merge tactics and the tcgen05 index scorer all needed new entries; the scorer would otherwise have stayed off at every 6-row width.
- Build time and memory grow with the number of widths.
- The selector draft's sampled accept declines at 6 rows (built for 5 and 8).

**Applicability.**
- Problem sizes: any block; context length does not matter.
- Parallel configs: TP8 and TP16, DCP equal to TP or none; rows are per rank.
- Concurrency: in the campaign's simulation, 1P5D engines see at most 5 requests at 44 concurrent and 11-12 at 104, so 5 or 6 rows per request fit; 8 rows do not.
- Other models: one max-rows constant from which every buffer and table derives fits any megakernel verify. vLLM's specialized K3.1 decode also stops at 64 rows.
- To generalize: 128 rows needs a claimed-expert engine with global-memory work lists and 32-bit routes, a WaveMoeTail that loops over token groups, larger mailboxes (the o-projection box grows from 14.7 to 29.4 MB at TP8) and wider projection tactics. KDA grids already scale.

**Measured gain.** 5 rows per request at 9/10/11/12 requests: 20.70/21.80/22.40/23.25 ms per step, against 324-344 ms with the eager stock verify (TP8/DCP8, about 100k-token prompts, forced acceptance); 6-11% below SGLang's stock step with expert parallelism 2. No change at 1-8 requests. The 6-row block, per generated token against the better of 5 and 8 rows: -1.93% at 2 requests, -1.07% at 3, -2.04% at 4 (forced acceptance); later adopted in serving.

**Alternatives.**
- Cap `--max-running-requests` at 8: no new widths. Cons: queuing at high concurrency.
- SGLang's stock graph above the envelope (today's fallback): no new kernels. Cons: stock speed.
- Several 64-row megakernel passes: reuses every kernel. Cons: experts and projections re-read their weights per pass.
- A 128-row tier: megakernel speed at high concurrency. Cons: new expert, tail and mailbox variants, more memory.

**Is this the best approach?** Yes for the mid-curve loads measured, where engines rarely exceed 10-12 requests. Once engines regularly run more than 64 rows (notably 8-row blocks above 8 requests), a two-pass verify or a 128-row tier pays off.

#### KDA3. Split each KDA head over 4 CTAs instead of 8 once the grid outgrows one wave

| | |
| --- | --- |
| Phase | target verify: KDA layers |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/kda/verify.py` (`SM103_TP8_VERIFY`, `verify_schedule`), `sgl_nvidia_mega/kimi_k31/sm103/k3/kda/kernel.py` (`KdaSplit`) |
| Default | on (GB300, 12 KDA heads per rank); switch: none |
| Numerics | bitwise: 4 and 8 CTAs per head give the same output, conv window and records (2 CTAs per head do not and are never used) |
| Served shapes | TP8 on GB300: 4 CTAs per head at 5 rows per request with 3-12 requests, 6 rows with 3-10, 8 rows with 4-8; 8 CTAs elsewhere. TP16 and other GPUs keep 8 |
| Depends on | KDA1 |
| Trace | ARIA groups M08 (R3-E, schedule part), M16, M23; original commits `58c224424d`, `fd4ace23eb`, `523f7a0103` |

**What it does.** `KdaSplit` runs each head's 128 x 128 FP32 state on a cluster of C CTAs. Each CTA owns 128 / C value rows and runs their recurrence; a fifth warp multicasts the gate decays, and CTA t mod C gathers token t's outputs for the output norm. The grid is C x heads x requests, with C = 8 by default. The TP8 table now sets C = 4 from 3 or 4 requests.

**Why it helps.** With 8 CTAs per head the grid grows by 96 CTAs per request: 384 at 4 requests, more than one wave on 152 SMs at the 2 CTAs per SM the default is compiled for. 4 CTAs halve the grid and halve the replicated prologue (each CTA convolves and normalizes every token's q and k). The per-row recurrence is unchanged, hence bitwise. At 1-2 requests the grid is small, and 8 CTAs give more parallelism.

**Constraints and drawbacks.**
- Keyed on the exact (requests, rows per request) on SM103 with 12 heads; TP16, `sm148` GPUs and unlisted widths take the default.
- 5 rows at 2 requests stays at 8: 4 CTAs are faster alone (5.66 vs 5.22 µs) but slower behind the in-projection GEMM (KDA4).
- 9-12 requests at 5 rows first copied the 8-request schedule unswept (KDA4 re-tiled them).

**Applicability.**
- Problem sizes: depends on requests and SM count, not context length.
- Parallel configs: at TP16 (48 CTAs per request) 8 CTAs fit one wave longer; not swept. DCP does not affect KDA.
- Concurrency: gain grows with requests.
- Other models: any cluster-split delta-rule recurrence (Kimi K3 KDA, GDN in Qwen3.5).
- To generalize: "the larger of 4 and 8 CTAs per head whose grid fits one wave" reproduces most entries; else sweep per GPU and TP (KDA4).

**Measured gain.** Kernel alone (one GB300, cold state, 5 rows per request): 10.72 to 7.18 µs at 4 requests, 16.71 to 9.42 µs at 8. Behind the in-projection GEMM: 26.5 to 23.0 µs per KDA layer at 4 requests, 34.4 to 26.1 at 8. Step at 5 rows per request (two GB300 nodes, TP8/DCP8, about 100k-token prompts, forced acceptance, four balanced A/B jobs): -0.18 ms at 4 requests, -0.58 ms at 8. Measured alone (KDA7, from the same commit, does not act at those widths).

**Alternatives.**
- SGLang's stock nv_cutedsl verify (`fused_kda_decode_mtp_dspark`): one CTA per (head, request); no cluster. Cons: 12 CTAs per request at TP8 leave most SMs idle at 1-4 requests, and one CTA walks the whole token chain.
- vLLM's specialized K3.1 decode (`KdaSplitB`): the same 4-CTA grid; this schedule matches it bitwise.
- A persistent grid looping over (head, request) tiles: one wave by construction. Cons: more code, and a persistent commit variant did not win (KDA8).

**Is this the best approach?** Yes on GB300 TP8 from 3 requests. It flips toward 8 CTAs for small grids (1-2 requests, TP16 at low counts) and maybe toward a persistent schedule on GPUs with fewer SMs. The hand-kept table is the weak part (KDA4).

#### KDA4. Tune the KDA schedule table behind its real neighbours, over bitwise-equal schedules only

| | |
| --- | --- |
| Phase | target verify: KDA layers |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/kda/verify.py` (`SM103_TP8_VERIFY`, `verify_schedule`) |
| Default | on (GB300, 12 KDA heads per rank); switch: none |
| Numerics | bitwise: every candidate was checked against the shipped schedule (output, conv window, FP32 records) |
| Served shapes | TP8 on GB300: re-tiled at 5 rows per request with 6 and 9-12 requests, at 8 rows with 2, 3 and 6; the whole 6-row table (1-10 requests) |
| Depends on | KDA3, KDA2 |
| Trace | ARIA groups M24 (KDA half) and M23 (6-row sweep); original commits `8d85e26427`, `fd8ec8170d` (KDA part) |

**What it does.** A schedule sets lanes per state row (8 or 16), the minimum CTAs per SM the compiler must fit (1-4) and CTAs per head (4 or 8); early loads stay off under ReplaySSM, and a sixth field turns on KDA5. The first table came from a standalone kernel sweep. This change re-swept every candidate inside the real PDL chain: in-projection SplitKGemm, KdaSplit, o-projection producer, cold weights and state, CUDA graph, timed from the GEMM's end to the producer's end. Only schedules bitwise equal to the shipped one were candidates. Eight 5- and 8-row entries changed; the 6-row table came from a 10-candidate sweep per request count.

**Why it helps.** The KDA kernel overlaps its neighbours through PDL: its CTAs launch while the GEMM's tail runs, and the producer stages weights before its own wait. A schedule's speed depends on the SMs it takes from them, which a standalone sweep cannot see. At 5 rows and 2 requests, 4 CTAs per head won alone and lost in the chain; at 8 rows and 2-3 requests, 8 CTAs with 16 lanes won in the chain.

**Constraints and drawbacks.**
- 27 hand-kept entries for one GPU and one TP, with measurement history in code comments (AGENTS.md wants it in the PR).
- Tied to its neighbours: a new in-projection tactic or release point (sgl-project/sgl-nvidia-mega#107 moves it) can make it stale.
- TP16 and other GPUs get the default, untuned.

**Applicability.**
- Problem sizes: one entry per (requests, rows per request); context length does not matter.
- Parallel configs: TP8 today; the method fits any TP and GPU.
- Concurrency: entries up to the 64-row envelope.
- Other models: timing a kernel inside its PDL chain, over bitwise-equal candidates, fits every per-shape table of a PDL-chained megakernel.
- To generalize: keep the chain benchmark as a script that regenerates the table per GPU and TP with the bitwise check.

**Measured gain.** Microseconds per KDA layer in the chain, previous to new. 5 rows: 15.0 to 12.0 at 6 requests, 16.7 to 16.0 at 9, 19.1 to 16.8 at 10, 19.3 to 16.9 at 11, 20.4 to 19.4 at 12. 8 rows: 11.7 to 10.9 at 2, 12.1 to 11.5 at 3, 19.7 to 16.8 at 6. 6 rows: 10.25 to 9.72 at 2, 12.80 to 12.66 at 5, 15.55 to 13.75 at 6, 20.18 to 18.39 at 10. Not measured alone in serving; times 69 KDA layers, expected -0.04..-0.20 ms per step at those widths. At 6 rows it was measured together with new DCP-merge tactics and the tcgen05 index scorer: -0.080/-0.027/-0.087/-0.002 ms at 1-4 requests (TP8/DCP8, forced acceptance, combined); the KDA table acts only at 2 requests there.

**Alternatives.**
- Standalone sweep: cheap. Cons: picks that reverse behind the GEMM.
- A grid-size rule (KDA3): no table. Cons: misses lane and occupancy choices worth 0.6-3 µs per layer.
- Build-time autotune in the chain: covers any GPU and TP; bitwise-equal candidates cannot change numerics or make ranks disagree. Cons: start-up time, timing noise, and AGENTS.md prefers sweep results as tables.

**Is this the best approach?** The method is: measure inside the chain and accept only bitwise-equal candidates, so tuning never touches numerics. The hand-kept table does not scale past one configuration; an offline chain-sweep script that regenerates it is the better tool.

#### KDA5. Let each CTA prepare only its own token's q and k, also when a block has fewer tokens than the cluster has CTAs

| | |
| --- | --- |
| Phase | target verify: KDA layers |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/kda/kernel.py` (`KdaSplit`, `store_own`, `send_own`), `sgl_nvidia_mega/kimi_k31/sm103/k3/kda/verify.py` (`SM103_TP8_VERIFY`, sixth field) |
| Default | on at 6 rows per request with 1-2 requests (TP8, GB300); switch: none |
| Numerics | bitwise (outputs, conv windows and FP32 records equal the replicated prologue's) |
| Served shapes | ReplaySSM verify with tokens per request at most the CTAs per head: 6 rows on 8-CTA clusters at 1-2 requests (new); 8 rows on 8 CTAs (already on mega main) |
| Depends on | KDA4 (a table field), KDA1 |
| Trace | ARIA group M23 (H-TGTB lever L5); original commit `dd5c901fa3` |

**What it does.** By default every CTA of a head's cluster convolves, activates and normalizes q and k for every token. In the token-owned prologue, CTA t does only token t, multicasts the normalized q and k to every CTA over distributed shared memory, and stores token t's K record, beta and conv window. Mega main ran it only when tokens equal CTAs (8 rows on 8 CTAs). The new `own_below` field runs it with fewer tokens: at 6 rows on 8 CTAs, CTAs 0-5 own tokens 0-5, CTAs 6-7 store and send nothing, and every q/k barrier expects 6 senders. The 6-row table uses it at 1-2 requests, moving 2 requests back from 4 to 8 CTAs per head.

**Why it helps.** At 1-2 requests the KDA kernel is short and its prologue is a large share. Each CTA now prepares one token instead of six; KdaSplit alone gets 0.7-1.3 µs faster.

**Constraints and drawbacks.**
- ReplaySSM only, and tokens per request at most the CTAs per head; 6 rows on 4-CTA clusters (3-10 requests) keep the replicated prologue.
- CTAs past the last token idle in the prologue, and every CTA now waits for its peers' q and k.
- Not measured alone in serving.

**Applicability.**
- Problem sizes: up to 8 rows per request on 8 CTAs; context length does not matter.
- Parallel configs: TP8 here; TP16 at 5-6 rows could use it (not tried).
- Concurrency: 1-2 requests; above that the table picks 4 CTAs per head.
- Other models: any cluster-split linear-attention verify with a per-token prologue (Kimi K3, GDN).
- To generalize: let CTA c own tokens c, c + C, ...; the non-ReplaySSM path already gives token t to CTA t mod C. That would cover 6 rows on 4-CTA clusters.

**Measured gain.** In-projection GEMM to o-projection producer chain (one GB300, cold, two GPUs), 6 rows per request: 8.77/8.47 to 8.28/8.20 µs per KDA layer at 1 request, 9.91/10.15 to 9.63/9.79 µs at 2. Times 69 layers, expected 0.02-0.03 ms per step. In serving it was measured only bundled with SGLang's one-launch sparse-verify view preparation (TP8/DCP8, forced acceptance): -0.10 ms at 2 requests, -0.03 ms at 1 (combined).

**Alternatives.**
- Replicated prologue (default): no cross-CTA wait before the recurrence. Cons: each CTA repeats every token's work.
- vLLM's `KdaSplitB` refinements (spread record stores over CTAs, leaner gate warp): built and measured, no gain in the chain.
- Early ReplaySSM verify (sgl-project/sgl-nvidia-mega#107, open): issues the predecessor-independent loads before the PDL wait, which needs the token-owned prologue; -1.54 µs per KDA layer at TP16, 1 request, 8 rows in a model-free chain. It builds on this rather than replacing it.

**Is this the best approach?** A free, bitwise step worth keeping, not the end state: ownership for any token-to-CTA ratio, combined with #107's early loads, would reach more widths.

#### KDA6. Hand the o-projection consumer's mailbox re-arm and fence to an idle warp group

| | |
| --- | --- |
| Phase | target verify: o-projection all-reduce consumer after every KDA and MLA attention; also the draft's hops |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/oproj/consumer.py` (`OprojConsumer`, `HANDOFF_BARRIER`), `sgl_nvidia_mega/kimi_k31/sm103/k3/common/mailbox.py` (`rearm`, `rearm_fence`) |
| Default | on; switch: none |
| Numerics | bitwise (same loads, sums and stores; only which thread re-arms and fences) |
| Served shapes | one-shot consumers with 4 poll groups and no x_moe publish: verify and draft hops up to 32 rows at TP8 and 16 rows at TP16 (including the TP16 fused producer + consumer). Two-shot consumers (TP8 33-64 rows, TP16 17-64) unchanged |
| Depends on | none |
| Trace | ARIA group M33 (KDA o_proj AR fence, v16mk); original commit `98387ff6f6` |

**What it does.** The o-projection all-reduce uses Lamport mailboxes: each rank multicasts its partial rows into every rank's slots, and the consumer polls until no slot holds the sentinel. It must then re-arm its slots and issue `fence.acq_rel.gpu`, so the re-arm lands before the slot's next remote publish (a race seen on VR200). Group 0 used to do this just before waiting for the AttnRes exchange. Now group 0 arrives at a named barrier once its poll loads return; group 1, idle after handing over its own sums, waits there, re-arms group 0's slots with its own, fences and exits.

**Why it helps.** On GB300 a GPU-scope fence costs a fixed L2 round trip of about 0.4-0.5 µs, even with no stores pending. In group 0 it sat between the last rank's arrival and the MoE input. Moving it to the kernel's end saved only 0.10-0.16 µs, because grid completion waits for it. An idle thread is the only place it costs nothing.

**Constraints and drawbacks.**
- Still safe: the re-arm follows the read, the fence precedes the thread's exit, and outputs are read only after grid completion.
- With an x_moe publish, two-shot or one poll group, the old order stays.
- It relies on group 1 staying idle.
- #141 adds no unit test of the new order, which AGENTS.md asks for.

**Applicability.**
- Problem sizes: the one-shot widths (32 rows at TP8, 16 at TP16); two-shot consumers need another idle thread.
- Parallel configs: TP8 and TP16; DCP does not matter.
- Concurrency: largest relative gain at 1-2 requests.
- Other models: any Lamport consumer that re-arms and fences; Kimi K3 (`sgl_nvidia_mega/kimi_k3`) and Qwen3.5 (`sgl_nvidia_mega/qwen3_5`) use the same mailboxes.
- To generalize: move the re-arm and fence to a group that is idle after its last useful store, behind a barrier after the reader's loads.

**Measured gain.** Microbenchmark (one GB300, late rank slots): consumer completion 0.38-0.51 µs sooner at 6-8 rows, 0.62-0.78 µs at 12-32 rows; 36 of 36 cases bitwise. Serving, measured alone (TP8/DCP8, two GB300 nodes, about 100k-token prompts, forced acceptance, one A/B job per block): -0.033 ms at 1 request and -0.049 ms at 2 (6 rows per request), -0.147 ms at 1 request (8 rows), nothing measurable at 2 requests (8 rows).

**Alternatives.**
- No fence (vLLM's TP8 verify consumer; mega main's RouteSitu since sgl-project/sgl-nvidia-mega#135): cheapest. Cons: relies on grid completion to order a relaxed re-arm before a remote multicast publish, which the VR200 race showed is unsafe.
- Fence at the kernel's end (`rearm_fence_end`): only 0.10-0.16 µs saved.
- Slots cleared off the critical path (rotating buffers, each cleared a step later by another kernel, as TensorRT-LLM's Lamport all-reduce does): no re-arm or fence in any consumer. Cons: more mailbox memory and a protocol change.

**Is this the best approach?** Yes as a local, bitwise fix while the fence must stay. A new design should clear slots off the critical path, which removes the cost from every consumer instead of hiding it in one.

#### KDA7. Release the next layer's AttnRes at the MoE tail's entry from 5 rows

| | |
| --- | --- |
| Phase | target verify: MoE tail to the next layer's AttnRes (every layer boundary) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/tail_runtime.py` (`EARLY`, `early_batches`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/tail.py` (`WaveMoeTail`) |
| Default | on; switch: none |
| Numerics | bitwise (launch order only) |
| Served shapes | TP8 at 5-64 rows (newly 5-8 rows: one request at 5, 6 or 8 rows per request). TP8 at 1-4 rows (front-mode tail) unaffected; TP16 stays at 9-64 rows |
| Depends on | none |
| Trace | ARIA group M08 (R3-E, tail part); original commit `58c224424d` |

**What it does.** At TP8 from 5 rows, the experts publish the latent and `WaveMoeTail` finishes the MoE tail. With `early` it releases its PDL dependent, the next layer's AttnRes kernel (the attention-residual mix and RMS norm that starts every layer), at entry instead of after its output multicast. The `EARLY` table went from 9-64 to 5-64 rows, so one-request verify gets it.

**Why it helps.** Before polling the tail's output, AttnRes reads only data from earlier layers, so its block statistics and exchange overlap the tail. It also releases the next in-projection GEMM sooner, which starts loading weights sooner. Safe because the experts kernel waits for its predecessors before releasing the tail, so this layer's o-projection rows are complete.

**Constraints and drawbacks.**
- Published (WaveMoeTail) widths only; the front-mode tail's own trigger modes are untouched.
- Correctness rests on the experts waiting before they release the tail.
- The in-projection starts 5.2 µs earlier but ends only 1.1 µs earlier: its 6 shared-memory stages preload about 20 MB of its 90 MB of weights per layer.

**Applicability.**
- Problem sizes: any WaveMoeTail width; context length does not matter.
- Parallel configs: TP8 here; TP16 already releases early from 9 rows.
- Concurrency: newly covers one request.
- Other models: any PDL chain whose successor has predecessor-independent work.
- To generalize: check the same argument for the front-mode tail, then release at entry for TP8 below 5 rows and TP16 at 1-8 rows.

**Measured gain.** One request, measured alone (KDA3, from the same commit, does not act here): -0.12 ms per step at 5 rows per request (20 of 20 cells negative, 95% interval -0.17..-0.07), -0.08 ms at 8 rows. Two GB300 nodes, TP8/DCP8, about 100k-token prompts, forced acceptance. In the trace, AttnRes starts 5.6 µs before the layer start instead of 0.4 µs (vLLM: 4.95 µs).

**Alternatives.**
- Release after the multicast (mega main at 5-8 rows): no ordering argument needed. Cons: AttnRes and the in-projection wait for the whole tail.
- L2 prefetch of the next in-projection's weights during the tail (vLLM prefetches 16 MiB; its in-projection ends 11.1 µs after AttnRes, against 13.2 µs here): turns the earlier start into a shorter GEMM; complementary.
- Late release of the in-projection's dependents (sgl-project/sgl-nvidia-mega#107, open): the opposite move at the next boundary, so the KDA CTAs stop parking beside the GEMM's; -84 µs per round at TP16, 1 request, 8 rows per request (forced acceptance); complementary.

**Is this the best approach?** Yes as a free launch-order change, but it converts only about a fifth of the earlier start into time. An L2 prefetch of the in-projection weights is needed for the rest.

#### KDA8. Fold the KDA commit with one transposed warp reduction per step

| | |
| --- | --- |
| Phase | DFlash round: KDA commit |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/commit.py` (`KdaCommit.fold_step`), `sgl_nvidia_mega/kimi_k31/dflash/commit.py` (`KdaCommit.prewarm`), `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime._tree_page`) |
| Default | on wherever the megakernel commits; switch: none |
| Numerics | bitwise (same additions; checked against SGLang's Triton fold and the previous kernel at both record dtypes) |
| Served shapes | any request count (one compile, symbolic batch), up to 8 accepted steps, BF16 or FP32 records; TP8 or TP16, with or without DCP |
| Depends on | KDA1; the one-launch `KdaCommit` on mega main (sgl-project/sgl-nvidia-mega#70) |
| Trace | ARIA group M31 (tier A layer, L3 first half); original commit `92e04c0bc7`; constraint from M22's `3ce61626f6` |

**What it does.** `KdaCommit` already replaces SGLang's commit (a prepare kernel, the Triton exact fold, two conv-window scatters) with one launch. Warp w owns 8 value columns and lane l holds keys 4l to 4l+3, so each fold step needs 8 dot products of length 128 per warp. Before, each column had its own xor butterfly: 40 shuffles per step. Now the 8 are reduced together: at offsets 16, 8 and 4, each lane keeps half of its remaining columns and adds its partner's copy of the same column; offsets 2 and 1 reduce one value; lane 4c ends with column c's dot, computes its update coefficient and broadcasts it. That is 17 shuffles per step. The added pairs are the butterfly's own, so the bits are the same.

**Why it helps.** Profiling (one GB300, 1 request) showed a latency-bound kernel: 0.53 issued warps per scheduler, DRAM 29% busy, an L2-warm state no faster than a cold one. The top stall (35%) was the shuffles and shared loads; fewer shuffles shorten it.

**Constraints and drawbacks.**
- At most 8 steps; head dim 128; SGLang's MambaPool layouts.
- The compile is keyed by the track interval, which follows the radix tree's page. Under DCP the tree pages at page size x DCP size, so the start-up pre-warm must compile for that page (`_tree_page`), or the first round compiles inside the step.
- The commit sits between the accept and the next round, but kernel gains of 4-22 µs per round barely reach the step.
- Bitwise only because the reference reduces each column with the same butterfly.

**Applicability.**
- Problem sizes: independent of context length; gain grows with requests.
- Parallel configs: per rank; any TP or DCP.
- Concurrency: 4 µs saved at 1 request, 22 µs at 8.
- Other models: the GDN ReplaySSM fold has the same structure; any warp that reduces several dot products at once (decode attention, small GEMV) can use it.
- To generalize: nothing model-specific; columns per warp set the halving stages.

**Measured gain.** Kernel alone (one GB300, 69 layers x 12 heads, FP32 records, cold L2): 41.6/60.1/81.5/105.1/122.5/189.1 to 37.5/55.0/74.4/92.8/109.2/167.0 µs at 1/2/3/4/5/8 requests (10-12%; BF16 alike). In serving alone (one A/B job, 6 rows per request, TP8/DCP8, forced acceptance): +0.020/-0.022/-0.003/+0.046/-0.039 ms at 1-5 requests, inside the noise. With KDA9 and two other levers: +0.013/+0.002/-0.078/-0.089/-0.041 ms (combined).

**Alternatives.**
- SGLang's commit: the reference. Cons: four launches.
- Persistent, bulk-copy-pipelined commit: measured, no better at 1 request, slower at 2-8. 4 lanes per column (2 shuffles a step): 15-25% slower from 8 times the shared reads.
- Lazy commit fused into the next verify, which already reads the checkpoint: saves one read and one write of the FP32 state (about 108 MB per request per round per TP8 rank; expected on the order of the commit's 27 µs in serving at 1 request). Cons: the radix cache's track snapshots and finished-request insertion read the committed state between rounds; vLLM's equivalent (about 40 µs at 1 request) still runs on the critical path at its next verify's start.

**Is this the best approach?** The best one-launch variant measured. The state round trip remains, and only a lazy or fused commit removes it, once the radix-cache reads are handled.

#### KDA9. Let the commit launch also write the round's committed lengths

| | |
| --- | --- |
| Phase | DFlash round: KDA commit |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/draft/commit.py` (`KdaCommit`, `kda_commit`), `sgl_nvidia_mega/kimi_k31/dflash/commit.py` (`KdaCommit._megakernel_kda_commit`), `sgl_nvidia_mega/kimi_k31/dflash/runtime.py` (`K31DFlashRuntime._commit`) |
| Default | on wherever the megakernel commits; switch: none |
| Numerics | bitwise (integer add) |
| Served shapes | as KDA8 |
| Depends on | KDA8 |
| Trace | ARIA group M31 (tier A layer, L3 second half); original commit `52e51e73e7` |

**What it does.** Before the commit, the round ran three dependent one-CTA kernels: an int64-to-int32 cast of the track slots, an int32-to-int64 cast of the commit lengths, and their add to the prefix lengths. Now `KdaCommit` reads the int64 track slots as they are, and one thread per request writes `new_lens = base_lens + commit_lens`, which the runtime returns. A simulated-acceptance round that set its own lengths keeps them.

**Why it helps.** Each tiny kernel is a dependent boundary on the main stream: 14.8 µs from the accept's last kernel to the commit at 1 request (6 rows per request, serving trace).

**Constraints and drawbacks.**
- Only where the megakernel commits; elsewhere the runtime computes the lengths.
- A state kernel now also produces bookkeeping, which any replacement commit must keep.

**Applicability.**
- Problem sizes, parallel configs, concurrency: all; a fixed per-round saving.
- Other models: any round whose casts and length adds can ride on a kernel that already has the inputs.
- To generalize: nothing model-specific.

**Measured gain.** Expected about 12.8 µs per round (14.8 µs less the 2 µs the commit then waits for the accept). In serving alone (one A/B job, 6 rows per request, TP8/DCP8, forced acceptance): +0.010/-0.006/-0.038/-0.056/+0.031 ms at 1-5 requests, inside the noise. Combined as in KDA8.

**Alternatives.**
- Let the accept write the lengths: also no extra launch. Cons: several accept implementations (SGLang's, the megakernel's top-p accept) would each need it.
- One fused cast-and-add kernel (for example from `torch.compile`): one launch instead of three. Cons: still a dependent boundary.

**Is this the best approach?** Yes: no launch beats one, and the commit is the one kernel every megakernel round runs.

### Target verify: MoE

#### MOE1. Launch the routed experts at the routing kernel's entry

| | |
| --- | --- |
| Phase | target verify: MoE routing -> routed experts |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/front.py` (`RouteSitu`, `EARLY_ROUTE`, `route_early`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts.py` (`ExpertsKernel` `warm`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts_runtime.py` (`PersistentExperts.prepare`, `PREGROUP`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/prepared.py` (`JOIN`, `PreparedMoE.run`) |
| Default | on; switch: none |
| Numerics | bitwise |
| Served shapes | TP8 verify steps of 9-40 rows (5-row blocks at 2-8 requests, 6-row at 2-6, 8-row at 2-5); GB300. TP16 and 5-8-row verify keep the late release. Plain decode at 1-2 rows already released early. |
| Depends on | none |
| Trace | ARIA group M09 (early release, in-kernel grouping, no gate/up join; its gated part is MOE4); campaign label R3-C (v4mk); original commit `832081e519` |

**What it does.** A MoE layer runs three kernels in a row: the front GEMM (router logits and the latent shard, published to a multicast mailbox), the routing kernel `RouteSitu` (top 16 of 896 experts, latent copy, MXFP8 "plan"), and the persistent routed experts. Before this change:
- routing released its dependents (`griddepcontrol.launch_dependents`) only at its end;
- at 9-32 rows a one-CTA kernel (`ExpertsGroupKernel`) then grouped the routes;
- the main stream waited for the shared expert's gate/up kernel before the experts.

At TP8 verify 9-40 rows, routing now releases the experts at its entry. Their launch and prologue (mbarriers, tensor maps, TMEM) overlap the logit poll and the ranking; their `griddepcontrol.wait` still returns only after routing completes. The experts group the routes themselves after the wait (no unit-table kernel), and run the grouping once without routes before the wait ("warm" pass: its first run is slow). They no longer wait for gate/up (`JOIN`).

**Why it helps.** One launch and two serialization points leave the path. In a 20-row trace the experts start 5.3 µs after the o-projection ends instead of 12.3-12.7 µs, and 6 µs before routing ends instead of 1.4 µs after. The net is only ~1.5 µs per layer: the experts' prologue had already overlapped the 3.1-3.4 µs unit-table kernel, and routing got 0.3-0.6 µs longer.

**Constraints and drawbacks.**
- An early persistent grid takes every free SM. It is safe because the trigger fires only after all routing CTAs (and the front GEMM's) are resident, so the polling chain cannot starve. At 5-8 rows it lost (routing +1.5 µs, experts -0.9 µs); the table excludes them.
- The experts grid must be co-resident (`check_residency`); it must not land before a kernel that needs those SMs. At 9-40 rows the gate/up kernel already holds its SMs.
- Pre-wait work may touch only state no predecessor writes. The existing 1-8-row engine reads its call counter there: two experts launches with no waiting kernel between deadlock (seen in a microbenchmark, not in serving).

**Applicability.**
- Problem sizes: measured 10-40 rows.
- Parallel configs: TP16 entries are empty (not measured, not a known limit).
- Concurrency: 2-8 verify requests.
- Other models: any persistent MoE or GEMM behind a short producer kernel; vLLM's Kimi decode (this code's origin) does the same.
- To generalize: measure TP16 and 41-64 rows; replace `EARLY_ROUTE` with a rule (consumer is a persistent grid, producer fully resident), keeping the 5-8-row exception if it still loses.

**Measured gain.** GB300, aggregated TP8/DCP8 engine on two nodes of one NVL72 rack, ~100k-token prompts, forced acceptance, same-node A/B in both orders, decode-step p50; measured alone. 20 rows (5-row blocks, 4 requests): -0.04 ms in the shipped tree's one job, -0.10 ms (SE 0.06) pooled over five jobs sharing the 20-row change. 40 rows: -0.10 ms (one job), -0.17 ms pooled. 32 rows (8-row blocks, 4 requests): -0.32 and -0.23 ms in two jobs. The expectation (-0.4 to -0.95 ms at 20 rows) was falsified.

**Alternatives.**
- SGLang stock: TopK (or its fused route + quant launch), then trtllm-gen MoE via FlashInfer (`flashinfer_mxfp4`) with PDL. Pros: maintained kernels. Cons: several launches; each prologue overlaps only its direct predecessor.
- Release early from the unit-table kernel instead. Measured: it stays on the path (8.5 µs span).
- Fold routing into the experts kernel. Pros: no boundary. Cons: 144-152 CTAs would each need the cross-rank logits and the top 16, or a grid barrier.
- Shorten routing: sgl-project/sgl-nvidia-mega#135 on main drops RouteSitu's re-arm fences (TP16: experts start 0.42 µs per layer earlier). Complementary; sgl-project/sgl-nvidia-mega#141 still has the fences.

**Is this the best approach?** Yes as a mechanism: bitwise, free at the served widths, one launch fewer. But the MoE time was elsewhere: the experts' own time after routing (69-71 µs at 20 rows, vLLM 61.9 µs), which MOE2 closed. It flips at 5-8 rows, or wherever the early grid takes SMs a later kernel needs.

#### MOE2. Run the TP8 routed experts on claimed work lists, bitwise to the static split

| | |
| --- | --- |
| Phase | target verify: MoE routed experts (also plain decode) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts.py` (`ExpertsKernel`: `claim_items`, `stream_claimed`, `decode`, `consume_claimed`, `fc2_dynamic`, `consume_static`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts_runtime.py` (`CLAIMED`, `STATIC`, `DYNAMIC`, `claimed_pairs`, `PersistentExperts.cuts`) |
| Default | on; switch: none |
| Numerics | bitwise |
| Served shapes | TP8: 9-64 rows on the claimed list, 4-8 rows on the static walk with claimed FC2 jobs; verify and plain decode; GB300. TP16 keeps the static engine. |
| Depends on | none (MOE1's warm pass hides its in-kernel grouping) |
| Trace | ARIA group M10 (first commit; its SharedDown part is MOE3); campaign label R3-K (v5mk); original commit `151187b6a4` |

**What it does.** The routed experts are one persistent kernel (MXFP8 activations x MXFP4 weights; FC1, SiTU, FC2). It used to split its weight stages statically over the grid. This ports the work-list schedules of vLLM's copy of the engine:
- 9-64 rows: one grid-wide list. FC1 tiles come first, then FC2 items of two tile pairs. CTA c starts on item c; a scheduler warp claims the next item from a global counter while the producer issues the current one. The engine groups the routes itself.
- 4-8 rows: the MMA warp walks the producer's static schedule, and FC2 tile-pair jobs are claimed from a counter.
- Bitwise: one CTA computes a claimed FC1 tile whole, but in the K segments the static split over `cut_grid` CTAs would make. Each segment has its own accumulator, summed in the static order, so outputs equal the static engine's at that grid.
- The counters start at -1 and the call's last claim resets them, so graph replays need no memset.

**Why it helps.** With a static split, the CTA that streams slowest sets the kernel's end, and CTA stream rates vary by a few us per call. Claiming lets fast CTAs take more items. One-GPU engine times: 20 rows 68.0 -> 63.1 µs, 5 rows 27.0 -> 23.8, 64 rows 149.3 -> 143.6, 4-8 µs faster at every width. That equals vLLM's best engine (62.0 µs at 20 rows).

**Constraints and drawbacks.**
- TP8 only (`assert`): it needs TP8's FC2 tile pairs. Capacity 9-64; at 64 rows the SMEM layout reaches 231,808 B, near the per-CTA limit.
- Two tile pairs per claim; one pair loses at 35+ rows.
- About 900 lines of hand-written schedule. vLLM's 64-row SMEM layout overlaps the unit-rows ring with the hidden staging rows (found by reading, not reproduced); this port moves the ring.
- An older hazard in this engine: the non-grouped hidden-image parity follows a shared call counter. An odd number of grouped calls between non-grouped calls would read stale images. K3.1's 92 MoE calls per step are even.

**Applicability.**
- Problem sizes and concurrency: 4-64 rows; verify 1-12 requests.
- Parallel configs: TP16 needs FC2 pairs. EP would need a different engine.
- Other models: MXFP4 MoEs on this engine (Kimi K3/K3.1). Pinning K segments to a virtual static grid works for any dynamic scheduler that must keep bits.
- To generalize: port FC2 pairs to TP16; state the TP8 gate in code as the FC2-tile requirement.

**Measured gain.** Same setup as MOE1; this change alone; pooled matched A/B, p50. 5-row blocks at 1/2/4/8 requests: -0.30/-0.36/-0.32/-0.63 ms. 8-row blocks: -0.34/-0.41/-0.55/-0.88 ms (-1.9 to -3.5% per step). Experts time from routing end: 70.0 -> 64.9-65.4 µs at 20 rows. SharedDown capped the 20-row gain until MOE3.

**Alternatives.**
- Static split with per-CTA stealing (the old engine, still TP16). Pros: simpler. Cons: 4-8 µs slower per layer.
- Stream-K or a CUTLASS persistent scheduler. Pros: generic. Cons: K fix-ups change the reduction order with the grid; Blackwell cluster launch control steals unlaunched CTAs, which does not suit a co-resident grid.
- Stock trtllm-gen MoE. Pros: maintained, PDL. Cons: separate routing, FC1, FC2 and finalize launches.
- Expert parallelism. Pros: wins at large batches. Cons: at 5-64 rows x top-16, per-rank expert counts vary, the slowest rank sets the step, and it adds dispatch and combine. TP gives every rank equal bytes.

**Is this the best approach?** Yes for TP8 4-64 rows on GB300: it matches vLLM's best engine and keeps the static engine's bits. It gives nothing where all CTAs stream evenly. TP16 needs a port first.

#### MOE3. Size the shared expert's down projection so it ends inside the routed experts

| | |
| --- | --- |
| Phase | target verify: MoE shared expert (down projection beside the routed experts) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/shared.py` (`SharedDown`, `down_shape`, `QUEUED`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/front.py` (`SPLITS`, `CLAIMED_SPLITS`, `down_sms`, `SharedFront`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/prepared.py` (`PreparedMoE`: `experts.grids`, `experts.cuts`) |
| Default | on; switch: none |
| Numerics | bitwise for the shared rows and at 17-24 rows; the 9-12-row entry also sets the experts' K split (see constraints) |
| Served shapes | TP8 verify: 9-12 rows on 8 SMs (5- or 6-row blocks at 2 requests); 17-24 rows on 6 SMs (5-row at 4, 6-row at 3-4, 8-row at 3). Unchanged: 13-16 queued, 25-32 on 4 SMs, 33-64 on 3. GB300. |
| Depends on | MOE2 (keeps the K split at 17-24 rows); MOE1 (experts resident before SharedDown launches) |
| Trace | ARIA groups M07 and M10 (second commit); campaign labels R2-A (v3mk), R3-K (v5mk); original commits `e8a4b3e370`, `0f85242523` |

**What it does.** Above 8 rows the shared expert is split. Gate/up + SiTU runs beside the front GEMM. The down projection (`SharedDown`: 11 MB of BF16 weights per rank, 112 tiles of 64 rows) runs on a side stream on the SMs the experts' grid leaves. It peer-stores rows into the MoE tail's reduce-scatter mailboxes, and the tail waits for them. `down_shape` picks the form: persistent (one 200 KB CTA per reserved SM) or queued (112 one-tile CTAs, two per SM, spilling onto expert SMs as they free). This change re-tunes the reserved SMs:
- 9-12 rows: 6 -> 8 (experts grid 146 -> 144);
- 17-24 rows: 4 queued -> 6 persistent, beside the claimed experts (grid 146). They keep the 148-CTA K split (`PersistentExperts.cuts`), so their bits do not change.

**Why it helps.** SharedDown streams ~45 GB/s per CTA: 2/4/8/16/112 CTAs take 122/62/32/17/5.3 µs. If it outlasts the experts, the tail waits and loses its early launch.
- 10 rows: on 6 SMs (~43 µs) it overran experts of 25-61 µs per layer. On 8 (33 µs) the overrun drops 2.6 -> 0.3 µs per layer, and the tail starts 1.6 µs before the experts' end instead of 1.8 µs after.
- 20 rows: MOE2 made the experts ~5 µs faster, and SharedDown (65.6 µs) then overran by 1.9 µs. On 6 SMs it takes 44.6 µs and ends 16.7 µs inside them.

**Constraints and drawbacks.**
- The right count depends on the experts' time (rows, expert overlap within a request, engine, GPU). It needed a re-sweep after MOE2. On VR200, sgl-project/sgl-nvidia-mega#99 (closed) chose 12 SMs at 9-12 rows and 8 at 25-64.
- Queued CTAs can spread out after the experts drain; persistent ones cannot. At 13-16 rows queued won (persistent 6 SMs: +0.05/+0.14 ms).
- A 2-per-SM persistent form was rejected: launched first, it could block the co-resident experts grid.
- Changing the experts' grid regroups FC1 partial sums (146 vs 148 CTAs: 0.006-0.008% of BF16 outputs differ). The 9-12-row entry moves the K split to 144. The original measurement saw no change on the engine of the time; this was not re-checked on sgl-project/sgl-nvidia-mega#141.
- A hand-tuned table keyed by benchmarked widths.

**Applicability.**
- Problem sizes: any width where a side kernel shares the GPU with a persistent grid.
- Concurrency: 2-4 verify requests (the 9-12- and 17-24-row entries).
- Parallel configs: TP16 has only a 25-32-row verify entry.
- Other models: any MoE with a dense shared expert beside persistent routed experts.
- To generalize: compute the count at build (down bytes / per-CTA rate vs the experts' expected time). Pin the experts' K split to a constant grid so the count never changes numerics.

**Measured gain.** Same setup as MOE1. 9-12 rows, alone: 5-row blocks at 2 requests -0.18 ms p50 (-1.4%), pooled over two jobs in both orders; nsys MoE exclusive -0.30 ms. 17-24 rows, on top of MOE2: MOE2 + MOE3 -0.53 ms at 20 rows vs -0.32 ms for MOE2 alone (different jobs). A matched job gave -0.32 ms (20 rows) and -0.30 ms (24 rows) for the same 6 SMs over 13-24 rows (a non-bitwise variant). vLLM's 8-CTA table at 20 rows was +1.5 µs per layer slower in a microbenchmark.

**Alternatives.**
- sgl-project/sgl-nvidia-mega#134 / #150 on main: a persistent peer-storing down GEMM on whatever SMs the experts leave, for the 1-8-row split-K chain (TP16 8 rows: 56 tiles on 8 SMs, no waves; AgentX P90 +3.7%, one run each). Pros: no table. Cons: it never takes SMs from the experts.
- The down on every SM after the experts (`SGLANG_NVIDIA_MEGAKERNEL_SHARED_ORDER=after`, an older opt-in for 1-8 rows). Cons: ~5 µs serial per layer.
- Down tiles as items in MOE2's claimed list. Pros: self-balancing. Cons: mixes BF16 and MXFP4 MMAs in one kernel.
- SGLang stock: the shared expert on an alternate stream. Cons: no control of SM placement.

**Is this the best approach?** Not long term. A table re-swept whenever the experts get faster, and different per GPU, is fragile. A build-time cost model or self-balancing schedule would hold across shapes. Until then, the per-width table with a pinned K split is measured and practical.

#### MOE4. Run the split-K shared expert on an urgent stream and let the MoE tail poll its rows instead of joining

| | |
| --- | --- |
| Phase | target verify: MoE shared expert -> MoE tail |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/front.py` (`GATED`, `shared_gated`, `SharedFront.gated`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/prepared.py` (`MoEScratch.urgent`, `PreparedMoE.finish`, `join_moe`), `sgl_nvidia_mega/kimi_k31/verify_executor.py`, `sgl_nvidia_mega/kimi_k31/k3/executor.py` |
| Default | on; switch: none |
| Numerics | bitwise |
| Served shapes | TP8 verify 5-8 rows (one request with a 5-, 6- or 8-row block); GB300. TP16 and plain decode keep the join. |
| Depends on | none |
| Trace | ARIA group M09 (gated part); campaign label R3-C (v4mk); original commit `832081e519` |

**What it does.** At 1-8 rows the shared expert is a chain of split-K kernels on a side stream: gate/up GEMM, SiTU, down GEMM, then a push kernel that peer-stores rows into the tail's reduce-scatter mailboxes. It runs beside routing and the routed experts. Before, the main stream waited for the chain's end event before the MoE tail. Now, at TP8 verify 5-8 rows:
- the chain runs on a top-priority stream, so its CTAs take freed SMs first;
- the tail does not wait for that stream; it already polls (Lamport) the rows the push kernel stores;
- the step joins the stream once, at its end (`join_moe` in both executors), so the captured graph closes the fork.

**Why it helps.** An event wait is a full dependency: the tail could not launch until the experts had fully ended. Without it, the tail keeps one programmatic (PDL) dependency on the experts and launches as their CTAs exit. In a 5-row trace:
- the tail started 2.7 µs before the experts' end instead of 0.5 µs after, and ended 5.1 µs after it instead of 7.2;
- the MoE section went from 46.5-47.1 to 44.5 µs per layer;
- the verify critical path dropped 155-169 µs per step.

**Constraints and drawbacks.**
- Safety rests on ordering. The join only kept the main stream from reusing x and h before the chain had read them. Each rank's push stores rows only after its GEMMs read x and h, and the tail polls its own rank's rows too, so it cannot pass before those reads finish. A tail that skipped its own slot, or a push before the last read, would be a silent race.
- Side work stays unjoined until the step ends; the next layer's chain queues behind the push on the same stream.
- A starved chain makes the tail spin to its fail-stop deadline; the top priority prevents that here.
- Only for the split-K chain (1-8 rows); wider batches use MOE3's split.

**Applicability.**
- Problem sizes: measured at 5 and 8 rows.
- Parallel configs: TP16's `GATED` entry is empty (not measured).
- Concurrency: one request per verify step.
- Other models: wherever a consumer already polls flags for a side stream's data, the event join is only a buffer-reuse guard that data flow can replace.
- To generalize: measure TP16 and plain decode; test the ordering argument.

**Measured gain.** Same setup as MOE1; measured alone (MOE1 does not run at these widths). One request with a 5-row block: -0.21, -0.24 and -0.27 ms p50 in three jobs running the shipped 5-row code (-1.9% in the shipped tree's job). One request with an 8-row block: -0.12 ms (one job).

**Alternatives.**
- Keep the join (previous). Pros: obviously safe. Cons: ~2.2 µs per layer on the critical path.
- sgl-project/sgl-nvidia-mega#133 on main: the split-K down GEMM peer-stores rows from its epilogue (main's `SplitKPushGemm`, not in sgl-project/sgl-nvidia-mega#141; no push launch), and a published tail polls them. It measured -162.7 µs per round at TP16 8 rows, together with the published tail. Complementary: MOE4 drops the join, sgl-project/sgl-nvidia-mega#133 drops the push kernel.
- The chain on the main stream after the o-projection (vLLM's GB300 TP16 order; opt-in `SGLANG_NVIDIA_MEGAKERNEL_SHARED_ORDER=oproj`). Pros: one stream. Cons: chain time on the critical path.

**Is this the best approach?** Yes at 5-8 rows: bitwise, and it removes a dependency the data flow already covers. Combine it with sgl-project/sgl-nvidia-mega#133's epilogue push. It flips if the tail ever stops polling its own rank's rows.

#### MOE5. Copy the routing kernel's MXFP8 plan into the 5-7-row routed experts

| | |
| --- | --- |
| Phase | target verify: MoE routing -> routed experts (activation quantization) |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts.py` (`PLAN_COPY_ROWS`, `plan_b8`, `plan_chunk`, `ExpertsKernel.copy_plan_x`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/front.py` (`SharedFront`) |
| Default | on at TP8 5-7 rows; switch: `SGLANG_NVIDIA_MEGAKERNEL_PLAN_COPY_ROWS` (development A/B, to be removed) |
| Numerics | bitwise |
| Served shapes | TP8, 5-7 rows (one request with a 5- or 6-row block; plain decode at 5-7 requests, not measured); GB300. 8 rows and more already copied. |
| Depends on | none |
| Trace | ARIA group M14; campaign label v9mk "#99-b plan copy"; original commit `ba2b8d1860`; related: sgl-project/sgl-nvidia-mega#99 |

**What it does.** The experts read activations as MXFP8. From 8 rows up, the routing kernel's copy role quantizes the latent once into a "plan" buffer, and each experts CTA cp.asyncs the bytes into shared memory (`copy_plan_x`). At 5-7 rows the same engine instead had each of its 128-132 CTAs load the FP32 rows and quantize the whole batch. This adds 5-7 rows to `PLAN_COPY_ROWS`, so those widths copy the plan too. The bytes are identical.

**Why it helps.** One quantization replaces 128-132 copies of it. That pays only when the quantization is on the critical path. On GB300 it is not: the experts quantize while their weight ring fills, and the copy moves the work into routing, which is on the path.

**Constraints and drawbacks.**
- Needs the non-grouped 8-row engine (`assert`); 1-4 rows are excluded.
- TP8 only. At GB300 TP16 8 rows the copy measured slower (sgl-project/sgl-nvidia-mega#133), and main keeps per-CTA quantization there.
- It lengthens routing (`plan_chunk`), which every expert waits for.
- The A/B switch must become a constant per-architecture table.

**Applicability.**
- Problem sizes: 5-8 rows; wider batches already use the plan.
- Concurrency: one verify request (5-7 rows); plain decode at 5-7 requests also takes it, not measured.
- Parallel configs: TP8; TP16 measured worse.
- Other GPUs: VR200 gained, because its faster experts expose the quantization.
- Other models: any MoE whose experts quantize activations per CTA.
- To generalize: decide per architecture (an `sm107/` copy that turns it on), not per benchmarked width.

**Measured gain.** GB300, aggregated TP8/DCP8, one request with a 5-row block, one A/B job, six samples per arm, forced acceptance: p50 +0.00 ms, mean +0.09 ms with it off. Neutral. It also sits in a five-lever draft-phase bundle (-0.07 to -0.26 ms per step, combined). VR200 TP8 5 rows (sgl-project/sgl-nvidia-mega#99): decode round -1.3%. GB300 TP16 8 rows (sgl-project/sgl-nvidia-mega#133): +55.2 µs per round (slower).

**Alternatives.**
- Per-CTA quantization (previous). Pros: overlaps the weight ring fill, no dependency on routing. Cons: redundant work.
- A standalone plan kernel (`ExpertsPlanKernel`). Cons: one more launch.
- SGLang stock: one fused route + quant launch (top 16, pack, MXFP8 quantization; SGLang's `python/sglang/srt/layers/moe/route_quant_handoff.py`) before trtllm-gen MoE. The same idea in stock form.

**Is this the best approach?** Not proven on GB300: neutral at 5 rows, and the opposite measured at TP16. It is bitwise and harmless here, and right where per-CTA quantization is exposed (VR200). Make it a per-architecture decision and drop the switch.

#### MOE6. Prefetch the next weights into L2 from the routed experts' drain ("experts ahead")

| | |
| --- | --- |
| Phase | target verify: MoE routed experts -> MoE tail and the next layer's attention projection |
| Code | `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts.py` (`PREFETCH_ROWS`, `ExpertsKernel.prefetch_next`, `stream`, `stream_claimed`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts_runtime.py` (`PersistentExperts.prepare` / `run`), `sgl_nvidia_mega/kimi_k31/sm103/k3/moe/prepared.py` (`EXPERTS_AHEAD`, `weight_ranges`, `PreparedMoE.bind_ahead`), `sgl_nvidia_mega/kimi_k31/k3/providers.py` (binding loop) |
| Default | on at the table's widths; switch: none (the development switch was removed) |
| Numerics | bitwise |
| Served shapes | TP8 rows 6, 8, 12, 16, 18, 24, 30 (6-row blocks at 1-5 requests, 8-row at 1-3). Keyed by rows, so plain decode at those widths takes it too (not measured). TP16 off. GB300. |
| Depends on | MOE2 (its claimed producer hosts the prefetch at 12-30 rows) |
| Trace | ARIA groups M28 and M31 (L7 part); campaign labels v13mk-ahead, v13.1mk, v14mk (R8-B2-AHEAD), tier A layer L7 (v15mk); original commits `6f3d51b6d1`, `e0e89826fd`, `7afadd9cfe`, `501555e984`, `c6fa7c7dea` |

**What it does.** The experts kernel takes a device table of up to 8 (address, bytes) rows. Once a CTA's producer has issued its last weight stage, it issues its share of 16 KB `cp.async.bulk.prefetch.L2` chunks, dealt round-robin over the grid. On the claimed list that happens after the list is exhausted and the end marker is queued. The table holds:
- this layer's MoE-tail up-projection shard (6.4 MB);
- then the first 16 MiB of the next layer's attention projection, capped below the smallest projection (~50 MiB) so later weights never enter.

It is bound once at build. `EXPERTS_AHEAD` lists the widths (TP8 `6:16,8:16,12:16,16:16,18:16,24:16,30:16`). No side stream, no extra launch.

**Why it helps.** During the experts' drain (MMAs, FC2 epilogues, partial exchanges) HBM is idle, and the tail and the next projection would then read cold weights. Now part of them come from L2. The tail shard goes first because it is read first; a chain benchmark found the projection alone worse than no prefetch.

**Constraints and drawbacks.**
- The cap matters: 32 MiB costs +0.9 to +1.4 µs per layer (prefetch still in flight delays the next kernels). sgl-project/sgl-nvidia-mega#132 also saw no gain from 32 MiB at TP16.
- Placement matters: before the end marker it slowed the last stages (+0.4 to +0.7 µs per layer at 12/16 rows).
- The one-GPU chain benchmark read 3-12x less than serving, so each width needs a serving A/B to size it.
- A static table of measured widths, which AGENTS.md discourages. 5 rows measured -0.065 ms, below its task's 0.08 ms bar, and was left out although 5-row blocks are served.
- Weights must stay at fixed, 16-byte-aligned addresses.

**Applicability.**
- Problem sizes: measured 5-30 rows. The cap should scale with drain time and L2 size.
- Concurrency: 1-5 verify requests with 6-row blocks, 1-3 with 8-row blocks.
- Parallel configs: TP16 off here (not measured); the mechanism applies.
- Other models: any memory-bound persistent kernel followed by weight-bound kernels whose addresses are known at build.
- To generalize: run it at every width `ExpertsKernel` serves, sized by serving A/Bs or a drain-time model; measure TP16.

**Measured gain.** GB300, aggregated TP8/DCP8 decode-only engine, ~100k context, forced acceptance, same-node A/B in both orders.
- 8 rows: -0.167 ms (-1.7%) first, -0.156 ms (-1.6%) with the static table. 6 rows: -0.151 ms (-1.7%). Measured alone.
- 12 / 16 rows, combined with two small changes (~24 and ~8 µs per step in microbenchmarks): -0.213 ms / -0.08 to -0.11 ms.
- 18 / 24 / 30 rows: -0.024 / -0.033 / -0.034 ms alone, inside single-job noise (±0.04 to ±0.08 ms).

Official PD runs with the 6/8-row table were +2.1% (c24) and +2.7% (c16) P90 tok/s/user, with other changes included. A projection from the step A/B attributes +1.5% / +1.6% to the prefetch.

**Alternatives.**
- A side-stream prefetch kernel (`sgl_nvidia_mega/kimi_k31/sm103/k3/common/prefetch.py`, unused in K3.1; Kimi K3's `sgl_nvidia_mega/kimi_k3/weight_prefetch.py`). Measured 0.48 ms slower at one request in this campaign: its CTAs and traffic compete with the critical path. vLLM reportedly measured -0.30 ms at 5 rows moving from side stream to in-kernel.
- Consumer-side TMA prefetch before `griddepcontrol.wait` (as `SharedDown` does). Pros: local. Cons: overlap starts only at the consumer's launch.
- L2 persistence (`cudaAccessPolicyWindow`). Cons: cannot hold 92 layers of weights; takes L2 from KV and activations. `cudaMemPrefetchAsync` migrates managed memory and does not fill L2.
- sgl-project/sgl-nvidia-mega#132 (open, TP16): the same mechanism at every width, next-layer attention weights only, 16 MiB; AgentX P90 about +3% (noisy attribution).

**Is this the best approach?** The in-kernel, producer-side form is the best measured option: it beats the side stream and uses idle HBM time. The static width table is not. The path is bitwise and never measured a loss at 16 MiB, so it should run wherever the experts run (TP16 too, as sgl-project/sgl-nvidia-mega#132 does), keeping the tail shard first and tying the cap to drain time.

### Tried and not adopted

These were built or measured during the campaign and are not part of the shipped defaults. Several are
still in the code behind a development switch and should be deleted or re-measured before merge.

| What | Where | Result | Status in #141 |
| --- | --- | --- | --- |
| cp.async warp split-K for the 8-row-or-smaller projections | IDX8 | +0.06..+0.23 ms per step: the weight staging slowed AttnRes | off; to be dropped |
| Index front on the main stream at 16 rows or fewer (`SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT=2`) | IDX2, IDX4 | -0.11..+0.05 ms on an early build | off; re-measure on the current stack or delete |
| mma.sync IndexerScore | IDX5 | slower than tcgen05 at every width | opt-in; delete |
| FusedIndexFront at every width | IDX2 | 0.14-0.22 ms per step slower at 40-64 rows | capped at 16 rows |
| Green-context SM partitioning of the MLA query | IDX3, IDX4 | at most 0.25 µs beyond the small front | not used |
| Megakernel draft attention around SGLang's DCP query all-gather and LSE combine | DRF1 | no gain | SGLang's whole MLA sublayer runs instead |
| Draft layer chain above 40 rows at TP8 | DRF1 | 0.05-0.63 ms slower than SGLang's layers at 64 rows | capped at 40 rows |
| Conv fold above 12 rows | DRF3 | +3.6 µs per round at 24 rows, +25.6 at 40 | capped at 12 rows |
| Split-K pool-head GEMM above 40 rows | DRF7 | cuBLAS faster at 64 rows | cuBLAS above 40 rows |
| 16-CTA rollout with 4 drafted tokens at 4 requests | DRF11 | +0.059 ms, unexplained | 8-CTA kernel there |
| Fold the DCP merge and W_UV into the sparse decode's epilogue | DCP4 | rejected in design: the decode would wait on all ranks | not built |
| vLLM's `DcpValue` merge tactic | DCP5 | best only at 5-10 rows, worse above 25 | not used |
| Persistent, bulk-copy-pipelined KDA commit; 4 lanes per column | KDA8 | no better at 1 request, slower at 2-8; 15-25% slower | not used |
| vLLM `KdaSplitB` refinements (spread record stores, leaner gate warp) | KDA5 | no gain in the chain | not used |
| Early routed-experts release at 5-8 rows | MOE1 | routing +1.5 µs, experts -0.9 µs | excluded by the table |
| Persistent SharedDown at 2 CTAs per SM | MOE3 | could block the co-resident experts grid | rejected |
| Side-stream L2 weight prefetch kernel | MOE6 | 0.48 ms slower at one request | in-kernel prefetch instead |
| 32 MiB experts-ahead prefetch | MOE6 | +0.9..+1.4 µs per layer | capped at 16 MiB |
| Aux projection after the sampling kernel; early aux store | RND11 | about 0 | on, behind switches; pick one schedule |
| TP-split aux fc (SGLang's `SGLANG_OPT_DFLASH_TP_AUX_FC`) | RND9 | step -0.03..-0.13 ms but acceptance length -0.34% | not used in the measured stack |

### Sources

- **This stack:** sgl-project/sgl-nvidia-mega#141.
  - Its original commits are on sgl-nvidia-mega's `k31pro-agentx/consolidated` branch.
  - It builds on sgl-project/sgl-nvidia-mega#87.
- **SGLang companions:**
  - sgl-project/sglang#54680 (the K3.1 DCP > 1 runtime bindings and hooks);
  - sgl-project/sglang#54674 (rank-local draft window attention under DCP);
  - sgl-project/sglang#54666 (the accept and KDA commit replayed from CUDA graphs);
  - sgl-project/sglang#54648 (ReplaySSM records in the SSM state dtype);
  - sgl-project/sglang#52165 (the transformer corrector draft, merged).
- **The one-request TP16/DCP1 stack on mega `main`:** sgl-project/sgl-nvidia-mega#111, #114, #116, #133,
  #134 and #135. Several entries compare against it.
- **End-to-end results:** the SemiAnalysis InferenceX AgentX submission, SemiAnalysisAI/InferenceX#5371.
