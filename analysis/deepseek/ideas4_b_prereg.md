# IDEAS4-B preregistration

Written before measuring the p524 output or choosing the metric arm.

## Defaults rejected

1. **Deduplicate every final top-25 by InChIKey-14 and refill from the existing candidate pool.** This is the obvious metric idea, but p524 cell 14 already does it and `an_key.md` measured the ceiling of the same operation on the earlier base/merged lists (43 excess slots, only +0.00056 MRR). I will not re-propose generic dedup unless the new p524 final output forces it.
2. **Recompute identities with another RDKit canonicalisation order (tautomer-first, raw InChIKey, or salt/charge stripping), then rerank on the corrected identities.** The official scorer is AST-pinned, and `an_key.md` found its order disagreement only on a constructed trap, not on audited structures. A different identity without a measured downstream consequence is not an idea.
3. **Treat random tie jitter or a generic reranker/gate as the gain.** Jitter is the mandatory control, not an arm; rerank features/gates on existing channels are explicitly dead. Any retained arm must beat ≥100 fit-selected jitter draws.

## Retained search direction

Audit where p524's *late* stages use a non-metric identity and measure whether the affected decision changes the official key14. This fits here because the task asks specifically for wasted slots or key mismatches, while the earlier `an_key` audit covered base/merged lists rather than every late-stage identity call.

Checks for each retained choice: project-specific (must name a p524 cell and metric consequence); not the default (must differ from generic dedup or canonicalisation); one-sentence rationale tied to measured p524 code/data.
