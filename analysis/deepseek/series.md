# SERIES — test-set scaffold consensus against the deep PubChem tier

## Verdict

**NO-GO.** Measured on the 100-molecule `big_depth` bench with the full ±10 ppm tier window and the
real modified-cosine graph, *every* implementable version of the idea returns **exactly +0.00000 board
points with a 95 % CI of [0, 0]** — not "small", zero: 13 (Murcko), 19 (generic) and up to all 33
(Tanimoto) of the 33 reachable molecules change rank, yet **not one crosses into the top 5 at any λ
from 0.25 to 8** (best rank reached: 14).

The ideas that do work are all oracles worth knowing about, because they say the *mechanism* is real
and the information is what is missing:

| variant (33 reachable molecules) | molecules in top 5 | board Δ | 95 % CI |
|---|---:|---:|---|
| neighbour's **top-1** Murcko scaffold, λ 0.25–8 | 0 | **+0.00000** | [0, 0] |
| neighbour's **top-1** generic scaffold, λ 0.25–8 | 0 | **+0.00000** | [0, 0] |
| N-1c arithmetic (cos⁴ × Tanimoto to neighbour top-1…3), λ 0.25–8 | 0 | **+0.00000** | [0, 0] |
| oracle: neighbours' **true** Murcko scaffolds | 2 | +0.00266 | [0, +0.0071] |
| oracle: neighbours' **true** generic scaffolds | 4 | +0.00503 | [+0.0006, +0.0112] |
| oracle: neighbour's **true structure** (Tanimoto) | 23 | +0.03408 | [+0.0213, +0.0474] |
| oracle: the molecule's **own** truth Murcko scaffold | 33 | +0.05591 | [+0.0408, +0.0719] |
| oracle: the molecule's **own** truth generic scaffold | 32 | +0.05295 | [+0.0382, +0.0692] |

Baseline of the same 100 molecules: board **0.00479** (rank-1 ×2, rank-5 ×4, rank-25 ×10, median rank
622.5). The +0.008 tie band (`absent.md` §5) is **not reached by any oracle that carries only a
neighbour's *scaffold*** — the two measured (+0.0027 Murcko, +0.0050 generic) sit at 1/3 and 5/8 of the
bar and their CIs touch 0 or barely clear it. The one neighbour-only oracle that does clear the bar
(+0.0341, exact neighbour structures) needs each neighbour's **exact answer**, which is the same
unsolved tier problem one hop away. The only other arms above the bar encode *the query's own answer*.

Two independent reasons, both measured:

1. **The evidence is never right where it is needed.** None of the 33 molecules that have a graph
   neighbour has its truth in the model's top 5 (median truth rank **902** of ~12,400 distinct keys).
   Their neighbours' top-1 candidate carries the query's truth scaffold **0 / 33** times, for Murcko and
   generic alike — so a "confident top-1" gate cannot help either (gating can only remove evidence).
2. **Scaffold identity is an all-or-nothing key.** The truth's Murcko scaffold is a **singleton in its
   own window** in 30 of 33 windows (generic: 26 of 33). Naming it correctly puts the truth at rank ≤ 2
   in 33/33 windows — that is the +0.056 oracle. Naming it *wrong* (the only thing a neighbour can do)
   moves nothing into a slot.

The N-1c network in `kz` is a post-hoc re-order of the 25 submitted rows and **never touches the deep
tier**; the thing TASK_SERIES asks for is a different channel and it measures zero.

---

## 1. What the N-1c cell in `kz` actually does

Decoded from the notebook: code cell index **14** (JSON cell 17), `_NNET_NOTEBOOK = True`,
`_NNET_ON = True`, `_NNET_LAM = 0.35`, `_NNET_ARM = "D"`, `_NNET_LOCK1 = True`, version **L1-1.1.0**
(`work/series_cells/c14.py`).

| piece | what it is |
|---|---|
| inputs | `submission.csv`, `test.parquet`, `train.parquet` (`grep pubchem\|pc_\|tier` → nothing) |
| graph | test–test modified cosine, τ = 0.6, ≥ 6 matched peaks, best over shared `[M+H]+`/`[M-H]−` |
| candidate bonus | `Σ_nb cos⁴ · Σ_k (1/k) · Tanimoto(candidate, neighbour's top-k SMILES)`, k ≤ 5 |
| arm D | library edges on (query ↔ known structures from `train.parquet`), edit-mass weighting on, **2 passes** |
| merge | `z(−log rank) + 0.35 · z(N)` over the 25 rows; `_NNET_LOCK1` keeps the plain leader at rank 1 |
| writes | `submission.csv` only — 25 rows per molecule, never a tier candidate |

So it is a **candidate-versus-neighbour-structure** similarity bonus applied *inside the 25 slots that
already exist*. It cannot add a deep-tier molecule, cannot see one, and has no code path to the PubChem
arrays. Its evidence is the neighbours' own submitted answers.

History (HANDOFF 1359-1373):

- public LAM sweep: `0 → 0.487`, `0.15 → 0.487`, `0.25 → 0.488`, `0.35 → 0.492`, **`0.50 → 0.484`**
  — the whole public gain is one λ value, and 0.50 falls *below* the no-network line;
- offline, same arithmetic on the hardbench top-25 (1,651 edges ≥ 0.6, 35 % of molecules with a
  neighbour): **np −0.0004 [−0.0017, +0.0010]**, tims +0.0007 [−0.003, +0.004]; λ 0.5/0.75/1.0 all
  negative; TAU 0.8 the only variant with CI ≥ 0 (+0.0006 [0, +0.0014]);
- 12-03 board: the family of *order-only overlays* that sits on top of the 25 rows is uniformly a tie
  (**NLC 0.514**, **parent512 0.514**, prior 1/(i+2) 0.513) against the 0.514 base.

## 2. The graph is real, and sparser than "compound series" suggests

Exact cell-14 `build_spectra` + `build_graph` (τ = 0.6, ≥ 6 peaks) on four populations:

| population | molecules | with ≥ 1 edge | edges | max degree | source |
|---|---:|---:|---:|---:|---|
| **hidden test set** (`data/test.parquet`) | 391 (of 400) | **114 (29.2 %)** | 109 | 5 | `series_test_graph.py` → `work/series_test_graph.json` |
| hidden set, earlier record | 400 | 114 | — | — | HANDOFF:1530 |
| `big_depth` bench | 91 (of 100) | 33 (36.3 %) | 23 | 3 | `series_graph_density.py` → `work/series_graph.json` |
| SIM shard 0 / 1 / 2 | 110 / 116 / 112 | 7.3 % / 6.0 % / 11.6 % | 6 / 6 / 8 | 2 | `work/series_graph.log` |
| SIM pooled (3 shards) | 338 | 91 (26.9 %) | 88 | 9 | `series_sim_graph.py` → `work/series_sim_graph.json` |

On the real hidden set the graph is **30 components, largest 16** — a series structure exists but the
typical molecule is isolated, and 277/391 molecules have no neighbour at all and cannot be reached.

Instrument note: the leak-free v66 SIM **cannot** carry the tier half of this test — it does not score
the deep PubChem tier (`pc_rank` is 99 by construction for non-PubChem rows, `absent.md` §2), so a tier
boost applied there would be invisible. The SIM is used here only for the **premise** (do neighbours
share truth scaffolds, §6) and for the graph-density table; the tier measurement is the `big_depth`
bench, the only instrument that computes a full ±10 ppm tier window for labelled molecules.

Consistency check: the hardbench rate in HANDOFF (35 % of molecules with a neighbour) matches the
bench's 36.3 % here.

## 3. The premise: spectral neighbours are not scaffold neighbours

For each of the 23 bench edges I compared the two **truths'** scaffolds (both molecules' answers are
known):

| pairs | same Murcko | same generic |
|---|---:|---:|
| modified-cosine edges (n = 23) | **1 (4.3 %)** | **2 (8.7 %)** |
| random pairs, same 100 molecules (n = 20,000) | 0.105 % | 0.205 % |

The single Murcko match is `GSWZRZQJRNVIQK–TZOSFPKGBGGPJE` (cos 0.9725). So the edge set is a 41×
(Murcko) / 42× (generic) enrichment over chance, but the base rate is so low that 22/23 edges carry the
**wrong** Murcko scaffold (21/23 the wrong generic one). A spectral series is a *chemical-family*
signal, not a *scaffold* signal.

## 4. Why scaffold identity is all-or-nothing

Inside a ±10 ppm window (median **12,403** distinct keys), look at the keys the model actually scores —
the top 2,000 plus the truth. The truth's Murcko scaffold occurs **once** there (median group size 1;
30/33 windows are singletons, 2 of size 2, one of 58). Generic scaffolds are nearly as specific
(26 singletons). The consequence:

- **Oracle, own truth scaffold:** truth lands at rank 1 in 30/33 and rank 2 in 3/33 → +0.0559
  [+0.0408, +0.0719]. This is the strongest single-feature discriminative key measured anywhere in
  this project — it beats the model outright.
- **A scaffold-consensus term is constant inside a group**, and a constant additive term cannot
  reorder within the group. So the best rank *any* scaffold-matching boost can give the truth is its
  rank inside its own truth-scaffold group — which is 1 or 2 here. The ceiling is high and it is
  reachable **only by naming the group correctly**.
- **Since the group is a singleton in the scored set, "naming the group" is exactly "naming the
  answer"**: no partial credit, and a neighbour that is 4 % likely to name your scaffold is worth
  nothing. (Caveat: the group sizes are counted over the scored keys, not the raw window; a fuller
  window could hold more members of the same scaffold, which would lower the oracle — so +0.0559 is an
  upper bound on the oracle and it does not affect the measured zero.)

## 5. Measured on the bench: exactly zero

`series_measure.py` (→ `work/series_measure.json`, `work/series_measure_per_node.csv`) scores the full
window of all 33 reachable molecules with the same sanpier scorer (`best_validation_model.pt`, ±10 ppm,
top 2000 distinct keys + the truth kept), then re-ranks with

```
score' = score + λ · sd(score) · z(consensus)
```

| channel | λ | wins / losses vs baseline | in top 5 | board Δ | CI |
|---|---:|---:|---:|---:|---:|
| neighbour top-1 Murcko | 0.25 … 8 | 12 / 1 | 0 | +0.00000 | [0, 0] |
| neighbour top-1 generic | 0.25 … 8 | 12 / 7 | 0 | +0.00000 | [0, 0] |
| N-1c Tanimoto | 0.25 … 8 | 20–24 / 9–13 | 0 | +0.00000 | [0, 0] |

The wins are real, often large, rank changes — 272 of them across all 33 windows × 21 arms, the largest
being `IZDFXCAKFKLZKP` 12,555 → 2,001 (the cap) — but the **best rank any non-oracle variant reaches
anywhere is 14** (`DNKJDVGELQHABD` 21 → 14 with the Tanimoto channel at λ 0.5; `KFPHMLBIJKJETD`
169 → 16 at λ 4). 21 of the 693 arm×window cells get inside the top 25 and **0 get inside the top 5**,
so every one of them lands **outside the 5-slot merge**, and rank > 5 pays 0 in the 1/rank board: the
credit is exactly zero. No λ in [0.25, 8] changes that — the boost is not the bottleneck, the
evidence is. (Even the one edge whose neighbour carries the query's truth scaffold,
`GSWZRZQJRNVIQK–TZOSFPKGBGGPJE`, moves the query's truth the wrong way: 122 → 127, because the
neighbour's *top-1 candidate* is not the truth.)

The oracles, for scale (`Q = 0.4 × 796/897 = 0.355` board points per unit of 5-slot MRR):

| oracle | in top 5 | board Δ | CI | what it needs |
|---|---:|---:|---|---|
| neighbours' true Murcko scaffolds | 2 | +0.00266 | [0, +0.0071] | each neighbour's *answer* |
| neighbours' true generic scaffolds | 4 | +0.00503 | [+0.0006, +0.0112] | each neighbour's *answer* |
| neighbour's true structure, Tanimoto | 23 | +0.03408 | [+0.0213, +0.0474] | each neighbour's *answer* |
| own truth Murcko scaffold | 33 | +0.05591 | [+0.0408, +0.0719] | the query's own answer |

Everything above the +0.008 bar requires the answer to something. There is no version of "derive the
neighbour's answer first" that escapes this, because the neighbour's answer is the same unsolved
tier problem — the neighbour's truth rank has the same median (902) as the query's.

## 6. The SIM says the premise is *fine* — for molecules the pipeline already gets right

Pooled SIM probe (`series_sim_graph.py`, 338 labelled molecules from the three local SIM shards, 88
edges, truth SMILES known, pipeline top-1 known from `work/budget/sim_rank_rows.parquet`):

| quantity | pooled SIM | `big_depth` bench |
|---|---:|---:|
| two graph neighbours' **truths** share a Murcko scaffold | **18.2 %** (16/88 edges) | 4.3 % (1/23) |
| neighbour's **top-1** == query's truth Murcko scaffold | **17.0 %** (15/88) | **0 / 33 (0 %)** |
| neighbour's **top-1** == query's truth generic scaffold | **21.6 %** (19/88) | **0 / 33 (0 %)** |
| the molecule's **own** top-1 == its truth Murcko scaffold | **69.6 %** (227/326) | 0 % (truth median rank 902) |

This is the mechanism, cleanly: on the SIM the chain works exactly as advertised —
`P(neighbour top-1 hits) ≈ P(truths share) × P(neighbour's own answer is right) = 0.182 × 0.70 ≈ 0.17`,
and it is measured at 0.170. The idea is sound. It dies for one reason: **on the population that
matters the own answer is already wrong**, so the neighbour's answer is wrong too, and the same chain
evaluates to ≈ 0.043 × 0 = 0.

Using a neighbour instead of your own answer is also a **4× degradation even when everything works**
(17.0 % vs 69.6 % on the SIM). A signal that is four times worse than the thing it is meant to repair
cannot repair it.

## 7. Board arithmetic — what "+0.00000" costs

From `budget.md` / `absent.md`: the board is 1/rank, these molecules are in the absent bucket whose
total is **+0.388**, and the tie band is **+0.008** (SE 0.016). Clearing it needs **5.31 %** of the
bucket recovered *at rank 1* (2.06 % of all molecules); clearing +0.015 needs 9.96 %.

| arm | board / Δ (12-03) | note |
|---|---:|---|
| current base (ICE/GL 0.5/0.5) | **0.514** | the line everything is measured against |
| `parent512` (order-only overlay) | 0.514 | tie |
| `NLC` (order-only overlay) | 0.514 | tie |
| prior `1/(i+2)` | 0.513 | ~tie |
| `vt2` | 0.504 | hurts |
| **this idea (best implementable variant)** | **Δ +0.00000** | needs 5.31 % of the bucket; delivers 0.00 % |

The deep tier's own deployable channel is +0.0048 (`absent.md`), i.e. 1.24 % of the bucket. The best
*measured* thing a neighbour can add on top of that is **0.000**.

## 8. What would have to change for this to be worth a slot

Three things, and only the third is not circular:

1. **The edge set would have to be scaffold-preserving.** 4.3 % on the bench is the ceiling of the
   graph, and it is a property of modified cosine on isomers — narrowing τ does not help (τ 0.8 was
   the only variant with CI ≥ 0 offline, i.e. the *fewest* edges).
2. **Each neighbourhood would have to contain at least one molecule the pipeline already solves.** On
   the hidden set 277/391 molecules are isolated and nothing is known about the connected ones. On the
   bench, of the 33 connected molecules **none** has its truth in the model's top 5 and 32/33 have it
   outside the top 25 — i.e. the connected set is the deep-tier miss set, and a neighbour's top-1
   candidate (the only thing the network can carry) is wrong by construction.
3. **Something else would have to solve a few series members first** — a lookup hit (already in the
   pipeline's main list), a formula-only structural assignment, or a better tier scorer. Given any
   correct member, §5 shows the payoff is large (`tan_oracle_nbr` +0.0341 [+0.0213, +0.0474] with
   exact structures; +0.0559 with exact scaffolds). That is a *seed-quality* problem, not a network
   problem, and it is the same "better tier scorer" that `absent.md` already asked for.

Do **not** ship: an order-only variant is a proven tie (NLC 0.514, parent512 0.514) and a tier-side
variant is a proven zero on the only instrument that can see the tier.

## 9. Reproduce

All scripts under `analysis/deepseek/`, run from the repo root with `py -3.14 -X utf8`:

| script | writes |
|---|---|
| `series_test_graph.py` | `work/series_test_graph.json` — hidden-set graph (114/391, 109 edges, 30 components) |
| `series_graph_density.py` | `work/series_graph.json` + `work/series_graph.log` — bench/SIM density, 23 bench edges |
| `series_sim_graph.py` | `work/series_sim_graph.json` — pooled SIM premise (17.0 % / 21.6 %) |
| `series_tier1.py` | `work/series_t1/w_*.parquet` — full window of the 33 reachable molecules, resumable |
| `series_measure.py` | `work/series_measure.json`, `work/series_measure_per_node.csv` — §4/§5 |
| `series_premise.py --skip-groups` | `work/series_premise.json` — edge premise (1/23 Murcko, 2/23 generic vs 0.105 % / 0.205 % random) |

Sanity checks done: the truth rank recomputed in `series_t1` matches `big_depth_bench.json` exactly on
33/33 windows; neighbour top-1 scaffolds are non-empty everywhere (the 0/33 hit rate is not an
empty-string artefact); the generic channel was re-run after fixing `MakeScaffoldGeneric` to be applied
to the Murcko scaffold rather than to the whole molecule.
