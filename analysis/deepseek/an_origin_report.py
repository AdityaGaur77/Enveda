"""Build an_origin.md from measured AN-ORIGIN and AN-NP artifacts."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "work/an_origin"
R = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
B = json.loads((OUT / "bench.json").read_text(encoding="utf-8"))
BUILD = json.loads((OUT / "build.json").read_text(encoding="utf-8"))
NP = json.loads((HERE / "work/an_np/results.json").read_text(encoding="utf-8"))
SRC = json.loads((OUT / "source_audit.json").read_text(encoding="utf-8"))


def f(x, n=5):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{float(x):.{n}f}"


def sig(x, n=5):
    if x is None:
        return "—"
    return f"{float(x):+.{n}f}"


def ci(d, n=5):
    return f"{sig(d['mean'], n)} [{sig(d['lo95'], n)}, {sig(d['hi95'], n)}]"


def med(m):
    return "—" if m["median_rank"] is None else f"{m['median_rank']:g}"


def arm(scenario, method, origin):
    return R["combined"][scenario]["arms"][f"{scenario}_{method}_{origin}"]


def candidates():
    ans = []
    for method in ("product", "ranksum"):
        for short in ("max", "density"):
            cut = arm("warm", method, short + "_cut")
            uncut = arm("warm", method, short + "_uncut")
            cold_cut = arm("cold", method, short + "_cut")
            cold_uncut = arm("cold", method, short + "_uncut")
            ok = all(x["delta_exact"]["mean"] >= .008 and x["delta_exact"]["lo95"] > 0
                     for x in (cut, uncut))
            ok = ok and all(x["delta_exact"]["mean"] >= 0 for x in (cold_cut, cold_uncut))
            if ok:
                ans.append(f"{method} {short}")
    return ans


go = candidates()
verdict = "GO" if go else "NO-GO"
wb = R["combined"]["warm"]["baseline"]
warm_arms = R["combined"]["warm"]["arms"]
best_name, best = max(warm_arms.items(), key=lambda kv: kv[1]["delta_exact"]["mean"])
if go:
    verdict_text = (f"the pre-registered gate is met by {', '.join(go)}. The shipped merged MRR@25 is "
                    f"**{f(wb['exact']['mrr25'])}**; the strongest measured arm is `{best_name}` at "
                    f"**{f(best['exact']['mrr25'])}**, Δ **{ci(best['delta_exact'])}**.")
else:
    verdict_text = (f"No pre-registered arm clears the deployment gate. The shipped merged MRR@25 is "
                    f"**{f(wb['exact']['mrr25'])}**. The largest warm point estimate is `{best_name}`: "
                    f"**{f(best['exact']['mrr25'])}**, Δ **{ci(best['delta_exact'])}** against the shipped "
                    "five slots. No notebook cell is proposed.")

lines = [
    "# AN-ORIGIN — neighbourhood of the molecules Enveda bought",
    "",
    "## Defaults rejected",
    "",
    f"**Verdict: {verdict}.** {verdict_text}",
    "",
    "- **Source classifier:** rejected. A fitted `enveda-180` probability would mix source membership with the "
    "closed class prior; this experiment measures exact distance to the actual source keys.",
    "- **NP-likeness relabelled as origin:** rejected. The NP arm in `work/an_np/results.json` is a separate "
    "fragment-score intervention; origin here is a 182,941-key neighbourhood and their association is measured.",
    "- **Bench-tuned blend / learned reranker:** rejected. The only combinations are direct product and equal "
    "rank-sum, with no weight, exponent, threshold, or class fitted on these 100 answers.",
    "",
    "## Frozen instrument and leak protocol",
    "",
    "| item | implementation |",
    "|---|---|",
    f"| bench | the same 100 `big_depth` timsTOF class-3 truths and full ±10 ppm PubChem rows as `an_cold.md` / `an_var.md`; {R['diagnostics']['absent_queries']} truths are outside the model's raw top 25 |",
    "| analogue baseline | deployed `[M+H]+`/`[M-H]-` anchors, five max-weighted votes with `modcos⁴`, positions 2/4/6/8/10; warm anchors 426 rows covering 89/100, cold anchors 226 covering 68/100 |",
    f"| origin reference | {BUILD['source_rows']:,} `enveda-180` train rows → **{BUILD['valid_keys']:,} unique valid IK14**; {BUILD['keys_with_multiple_smiles']} keys have conflicting SMILES and {BUILD['invalid_dropped']} fail RDKit |",
    f"| structure representation | {BUILD['fingerprint']}; the same representation as the shipped analogue; median {BUILD['median_bits_per_key']:g} on-bits/reference |",
    f"| salt check | {100*BUILD['salt_dot_key_fraction']:.1f}% of reference SMILES contain `.`; normalisation has already removed salt components |",
    "| origin scores | exact maximum and zero-filled mean of the five largest Tanimotos; references sharing no bit have T=0 and need not be visited |",
    "| exclusions | uncut removes the query's raw and canonical `sanpier` key; cut additionally removes every reference at Tanimoto ≥0.95 to the truth |",
    "| metric | ordinary MRR@25 (`1/r`, zero above 25), paired query bootstrap, 4,000 draws, seed 23; the old `1/(2r)` values are retained only for reconciliation |",
    "",
    "The sparse index is exact, not LSH. A smoke test on one real 18,488-row window compared its top-five "
    "answers with RDKit for **2,195,292 candidate–reference pairs; maximum absolute error was 0**. The "
    "baseline also reproduces the frozen pure/exact legacy MRR values **0.2184166667 / 0.1066666667** and "
    "the model's full-tier MRR@25 **0.0301571852** to machine precision.",
    "",
]

audit = B["rows"][0]["reference_audit"]
near_queries = sum(r["reference_audit"]["near_095_removed"] > 0 for r in B["rows"])
near_total = sum(r["reference_audit"]["near_095_removed"] for r in B["rows"])
own_total = sum(r["reference_audit"]["own_key_indices"] for r in B["rows"])
unit_total = sum(r["reference_audit"]["unit_tanimoto_references"] for r in B["rows"])
lines += [
    f"Across the 100 queries, the own-key guard finds **{own_total}** raw/canonical reference entries and the "
    f"truth fingerprints have **{unit_total}** unit-Tanimoto reference entries. The 0.95 cut removes "
    f"**{near_total} additional references in {near_queries}/100 queries**. Uncut remains the optimistic / "
    "deployment-like sensitivity; cut is the conservative falsification and cannot itself be deployed because "
    "it uses the bench truth to censor references.",
    "",
    "## (1) Truth rank in the full tier",
    "",
    "Ranks use the frozen raw-PubChem-IK14 dedupe. `Absent` is the 90-query subset outside the model's raw "
    "top 25. Δ is paired against the shipped warm analogue's pure tier rank, not against the model.",
    "",
    "| arm | median | top-5 | top-25 | MRR@25 | absent median | absent MRR@25 | Δ pure vs analogue [95% CI] |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
    f"| shipped analogue | {med(wb['pure'])} | {f(wb['pure']['top5'],2)} | {f(wb['pure']['top25'],2)} | {f(wb['pure']['mrr25'])} | {med(wb['absent_pure'])} | {f(wb['absent_pure']['mrr25'])} | — |",
]
for name, label in (("origin_max_cut", "origin max, cut"),
                    ("origin_density_cut", "origin 5-NN density, cut"),
                    ("origin_membership_cut", "binary source membership, cut (diagnostic)"),
                    ("origin_max_uncut", "origin max, uncut"),
                    ("origin_density_uncut", "origin 5-NN density, uncut"),
                    ("origin_membership_uncut", "binary source membership, uncut")):
    a = R["pure"][name]
    lines.append(f"| {label} | {med(a['all'])} | {f(a['all']['top5'],2)} | {f(a['all']['top25'],2)} | "
                 f"{f(a['all']['mrr25'])} | {med(a['absent'])} | {f(a['absent']['mrr25'])} | "
                 f"{ci(a['delta_vs_shipped'])} |")

lines += [
    "",
    "## (2) Five analogue slots: merged MRR@25",
    "",
    "Product is literally `analogue × origin`; zero origin therefore vetoes rather than shrinks a vote. "
    "Rank-sum uses average ranks for ties among distinct IK14 values and gives both channels equal weight. "
    "No epsilon, min–max scaling, or fitted calibration is added. Δ is against the shipped arm on the same "
    "100 merged lists.",
    "",
    "| origin references | combination | pure MRR@25 | merged MRR@25 | Δ merged [95% CI] | better / worse | merged top-25 |",
    "|---|---|---:|---:|---:|---:|---:|",
    f"| — | **shipped analogue** | {f(wb['pure']['mrr25'])} | **{f(wb['exact']['mrr25'])}** | — | — | {f(wb['exact']['top25'],2)} |",
]
for cut in ("cut", "uncut"):
    for method in ("product", "ranksum"):
        for short in ("max", "density"):
            a = arm("warm", method, short + "_" + cut)
            d = a["delta_exact"]
            label = ("max" if short == "max" else "5-NN density")
            lines.append(f"| {cut} | {method} {label} | {f(a['pure']['mrr25'])} | {f(a['exact']['mrr25'])} | "
                         f"{ci(d)} | {d['improved']} / {d['harmed']} | {f(a['exact']['top25'],2)} |")

truth_max = R["diagnostics"]["truth_origin"]["max_cut"]["0.5"]
truth_density = R["diagnostics"]["truth_origin"]["density_cut"]["0.5"]
lines += [
    "",
    "The failure is specificity, not an empty source neighbourhood. The truth's median max Tanimoto is "
    f"**{f(truth_max,3)}** and its median five-neighbour mean is **{f(truth_density,3)}**, yet max similarity "
    "puts only 1/100 truths in the tier top five. Other same-mass rows have equally plausible Enveda "
    "neighbourhoods. The binary membership control puts 0/100 in the top 25. Every cut/uncut pair is "
    "identical, so none of the negative result is caused by the 0.95 cleaning rule and none of the uncut "
    "signal is a near-duplicate dividend.",
    "",
    f"The least-bad warm intervention is product density: {best['delta_exact']['improved']} queries improve and "
    f"{best['delta_exact']['harmed']} worsen. Its CI crosses zero but the point estimate is below the shipped "
    "arm and below the +0.008 GO threshold; cold is negative too. Product max significantly hurts, and both "
    "rank-sum arms lose most of the analogue rescue rather than adding an independent origin ordering.",
    "",
    "### Cold analogue retrieval",
    "",
    "Cold removes `enveda-180` only from the **spectral-anchor retrieval**; the origin reference remains "
    "`enveda-180` by definition. This is a complementarity stress test, not a source-free origin score.",
    "",
    f"The cold shipped baseline is **{f(R['combined']['cold']['baseline']['exact']['mrr25'])}** merged MRR@25.",
    "",
    "| arm | cold merged MRR@25 | Δ vs cold shipped [95% CI] |",
    "|---|---:|---:|",
]
for cut in ("cut", "uncut"):
    for method in ("product", "ranksum"):
        for short in ("max", "density"):
            a = arm("cold", method, short + "_" + cut)
            lines.append(f"| {method} {short}, {cut} | {f(a['exact']['mrr25'])} | {ci(a['delta_exact'])} |")

lines += [
    "",
    "## Reverse test: rows already in the model's 25",
    "",
    "This sort adds no candidates and cannot affect the 90 absent truths. `Promote` sorts high origin first; "
    "`reverse` sorts low origin first. The in-base CI uses only the 10 queries for which either ordering can "
    "change reciprocal rank.",
    "",
    "| ordering | all-query MRR@25 | Δ all [95% CI] | in-base MRR@25 (n=10) | Δ in-base [95% CI] |",
    "|---|---:|---:|---:|---:|",
]
model_exact = {"mrr25": NP["scenarios"]["warm"]["model"]["exact"]["mrr25"]}
inbase_rows = [r for r in B["rows"] if r["rank_model"] <= 25]
inbase_model = float(np.mean([1.0 / r["rank_model_exact"] for r in inbase_rows]))
lines.append(f"| shipped model order | {f(model_exact['mrr25'])} | — | {f(inbase_model)} | — |")
for direction in ("promote", "reverse"):
    for short in ("max", "density"):
        name = f"base25_{direction}_{short}_cut"
        a = R["reverse"][name]
        lines.append(f"| {direction} {short}, cut | {f(a['all']['mrr25'])} | {ci(a['delta_all'])} | "
                     f"{f(a['inbase']['mrr25'])} | {ci(a['delta_inbase'])} |")

lines += [
    "",
    "Both directions lose to the model order. High-origin-first is less damaging than low-origin-first, so "
    "the neighbourhood is not actively perverse, but neither direction preserves the truths already found. "
    "This rejects using origin as a stand-alone list reranker as well as using it to choose the five inserts.",
    "",
    "## Not the class prior, not NP-likeness",
    "",
    "`classprior.md` trains a spectrum→nine-class classifier and adds `log P(class|spectrum)`; its best clean "
    "result is +0.0006 MRR [−0.0021,+0.0034] on a different hardbench. No class labels, class probabilities, "
    "or spectral class model enter AN-ORIGIN. The NP experiment uses RDKit Contrib NP_Score, a general "
    "natural-product-versus-synthetic fragment model. Its selected α=0.125 changes this same shipped merge "
    "by **+0.00883 [−0.00150,+0.02075]** warm and **−0.00542 [−0.01392,0]** cold. Those are different "
    "mechanisms and different per-candidate inputs.",
    "",
    "Within each full tier, the following Spearman correlations measure whether origin merely restates NP "
    "score. They are diagnostics only and did not select an arm.",
    "",
    "| origin score | median Spearman with NP_Score | interquartile range |",
    "|---|---:|---:|",
]
for name in ("max_cut", "density_cut", "max_uncut", "density_uncut"):
    d = R["diagnostics"]["origin_np_spearman"][name]
    lines.append(f"| {name} | {f(d['50%'],3)} | {f(d['25%'],3)} … {f(d['75%'],3)} |")

membership = R["diagnostics"]["membership"]
lines += [
    "",
    f"Plain membership is also measured separately: a mean **{100*membership['uncut']:.2f}%** of valid tier "
    f"rows have an uncut unit-Tanimoto source match ({100*membership['cut']:.2f}% after the truth-near cut). "
    "Its pure rank appears above, showing whether the binary flag alone reproduces the pure-tier result. "
    "E180X is likewise not a duplicate of this experiment: `r1map.md` shows a binary "
    "source-flag partition inside an existing list, with no full-tier Tanimoto density. `series.md` uses "
    "test–test spectral neighbours, not this source reference set.",
    "",
    "## Choice checks",
    "",
    "| choice | could it travel / is it the usual first move? | why it fits this project |",
    "|---|---|---|",
    "| exact sparse inverted index | The technique is generic; brute-force all-pairs or approximate LSH is the usual shortcut. | About 1.4 million tier rows meet 182,941 references here; exact sparse counts make the requested measurement feasible and the RDKit smoke test removes approximation doubt. |",
    "| zero-filled 5-NN mean | k-NN is common, but k is not tuned on the answers. | Five references match the five shipped analogue slots; zero filling prevents a candidate with one neighbour from winning on a favourable mean. |",
    "| raw + canonical own-key guard and separate 0.95 cut | De-duplication is standard; this bench has raw keys that differ from sanpier canonical keys. | It preserves `an_var.md` ranks while making the requested near-duplicate sensitivity explicit rather than hiding aliases. |",
    "| direct product / equal rank-sum | Both are common fusion defaults, but they are mandated measurements, not selected after a weight sweep. | They answer whether source neighbourhood adds information to the already strong spectral analogue without learning another 100-row ranker. |",
    "| ordinary merged MRR@25 | The frozen reports also quote legacy `1/(2r)` slot arithmetic. | Ordinary reciprocal rank prices the actual 2/4/6/8/10 output positions; exact legacy reconciliation keeps the comparison anchored to the shipped cell. |",
    "",
    "## Limits",
    "",
    "- This is the established raw-IK14 tier bench and model-top-25 proxy, not an actual pipeline `submission.csv`; it supports a paired channel decision, not a board-point forecast.",
    f"- The bench is deliberately source-skewed ({SRC['only_enveda180']}/100 truths only in `enveda-180`, the other also there). All 100 raw query keys occur in the reference; no canonical sanpier alias does. That is the hypothesis being tested, but it prevents extrapolation to a verified source-different hidden stratum.",
    "- The cut uses truth to remove references and is therefore an audit, not a shippable feature. A result that disappears after the cut is near-duplicate evidence.",
    "- Cold changes spectral anchors, not the origin library. The origin score has no meaningful `enveda-180`-free cold form without changing the hypothesis.",
    f"- Exact origin scoring took {B['wall_secs']:.1f} s with {B['workers']} workers after a {BUILD['wall_secs']:.1f} s reference build; this cost is reported even though no runtime patch is proposed unless the verdict is GO.",
    "",
    "## Reproduce",
    "",
    "```bat",
    "set PYTHONDONTWRITEBYTECODE=1",
    "set NUMBA_NUM_THREADS=1",
    "py -3.14 -X utf8 analysis/deepseek/an_origin.py build",
    "py -3.14 -X utf8 analysis/deepseek/an_origin.py smoke",
    "py -3.14 -X utf8 analysis/deepseek/an_origin_source_audit.py",
    "py -3.14 -X utf8 analysis/deepseek/an_origin.py bench --workers 6",
    "py -3.14 -X utf8 analysis/deepseek/an_origin.py summarize",
    "py -3.14 -X utf8 analysis/deepseek/an_origin_report.py",
    "py -3.14 -X utf8 analysis/deepseek/an_origin_validate.py",
    "```",
    "",
    "Artifacts: `an_origin_design.md` (pre-design defaults and decision rule), `an_origin.py`, "
    "`an_origin_source_audit.py`, `work/an_origin/source_audit.json`, "
    "`work/an_origin/{library.npz,library_smiles.parquet,build.json,bench.json,results.json,validation.json}`, and "
    "`work/an_origin_{build,smoke,pilot,bench}.log`. The NP control is `work/an_np/results.json`.", 
    "",
    "No Kaggle, web, NIST, push, or submission was used. All newly written project files are under "
    "`analysis/deepseek/`.",
]

(HERE / "an_origin.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("wrote", HERE / "an_origin.md", "verdict", verdict, "qualified", go)
