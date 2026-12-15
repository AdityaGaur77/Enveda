"""Generate analysis/deepseek/an_np.md from the frozen AN-NP result rows."""
from pathlib import Path
import json

import an_np as n

R = n.read_json("results.json")
PRE = n.read_json("prepare.json")
BENCH = n.read_json("bench.json")
CAL = n.read_json("calibration.json")
SEL = float(R["selected_alpha"])


def f(x, digits=5):
    if x is None:
        return "—"
    return ("%.*f" % (digits, float(x)))


def signed(x, digits=5):
    return ("%+.*f" % (digits, float(x)))


def ci(d):
    return f"{signed(d['mean'])} [{signed(d['lo95'])}, {signed(d['hi95'])}]"


def med(m):
    return "—" if m["median_rank"] is None else ("%g" % m["median_rank"])


def arm_name(scenario, alpha):
    return scenario + "_np" + n.tag(alpha)


warm_primary = R["scenarios"]["warm"]["arms"][arm_name("warm", SEL)]
cold_primary = R["scenarios"]["cold"]["arms"][arm_name("cold", SEL)]
wd = warm_primary["delta_exact_mrr25"]
cd = cold_primary["delta_exact_mrr25"]
go = SEL > 0 and wd["mean"] >= 0.008 and wd["lo95"] > 0 and cd["mean"] >= 0
verdict = "GO" if go else "NO-GO"
wb = R["scenarios"]["warm"]["baseline"]
cb = R["scenarios"]["cold"]["baseline"]
reason = (
    f"the calibration-selected exponent is **α={SEL:g}**. On the untouched 100-query bench, the shipped "
    f"five-slot merge has warm MRR@25 **{f(wb['exact']['mrr25'])}**; NP weighting gives "
    f"**{f(warm_primary['exact']['mrr25'])}**, Δ **{ci(wd)}**. Cold gives "
    f"**{f(cold_primary['exact']['mrr25'])}** versus **{f(cb['exact']['mrr25'])}**, "
    f"Δ **{ci(cd)}**."
)
if not go:
    if SEL == 0:
        gate = " Calibration selects no NP term, so there is no intervention to ship."
    elif wd["mean"] < 0.008:
        gate = " The warm point estimate does not clear the project's +0.008 tie band."
    elif wd["lo95"] <= 0:
        gate = " The paired warm CI does not exclude zero."
    elif cd["mean"] < 0:
        gate = " The cold point estimate is negative."
    else:
        gate = ""
    reason += gate + " No notebook patch is proposed."
else:
    reason += " The pre-registered GO gate is met."

lines = []
lines += [
    "# AN-NP — NP-likeness for absent truths",
    "",
    f"**Verdict: {verdict}.** {reason}",
    "",
    "The primary endpoint is the actual five-slot merged-list MRR@25 on the established raw-InChIKey "
    "bench proxy, paired against the shipped analogue arm on the same queries. The pure tier rank and "
    "the slot-only reciprocal rank are secondary measurements, not substitutes for that endpoint.",
    "",
    "## Defaults rejected",
    "",
    "- **Class prior:** closed by `classprior.md`; no spectrum→class model is trained here.",
    "- **Per-window min–max or sigmoid NP factor:** rejected because this project already uses NP_Score=0 "
    "as a chemistry cutoff. `score = analog · exp(α·NP_Score)` makes that cutoff exactly neutral and "
    "uses no evaluation-tier moments.",
    "- **Tune on the 100 answers:** rejected because `an_cold.md` identifies 99/100 as `enveda-180`. "
    "The exponent is instead fit on 160 other class-3 timsTOF rows, all independently confirmed as "
    "`enveda-180`, with all 100 bench molecules excluded from calibration anchors.",
    "- **Replace the full tier ranking:** rejected because `an_var.md` shows that this needs an "
    "undeployed full-tier neural stage. The shipped max-vote and insertion positions remain fixed.",
    "",
    "## Instrument and leak protocol",
    "",
    "RDKit **2026.03.3** Contrib NP_Score loaded locally; no proxy was needed. For each valid PubChem "
    "row, `NP_Score` is computed before the stereo strip used by the analogue fingerprint. Failed NP "
    "scores receive factor 1, never an invented penalty. The pre-registered grid is "
    "`0, 0.125, 0.25, 0.5, 1, 2, 4`; calibration selects the largest MRR@25, with ties going to the "
    "smallest exponent.",
    "",
    "The baseline is `max_j(modcos_j⁴ · Morgan-Tanimoto_j)` over the same five anchors and the same "
    "±10 ppm tier as `an_var.md`, inserted at output positions **2,4,6,8,10**. The last cell of "
    "`casmi26-p514-kz.analog.ipynb` is byte-identical to `analog_cell.py`, SHA-256 "
    "`6cf24cdba62eae73110f0803c2082a93dde85bd2f47bd34c5fc179e6f75158c1`.",
    "",
    f"Calibration retrieval produced **{PRE['neighbour_rows']}** anchors for "
    f"**{PRE['queries_with_neighbours']}/{PRE['n_selected']}** queries. It dropped "
    f"**{PRE['drops']['raw_self']}** raw self-matches and **{PRE['drops']['bench_raw']}** links to bench "
    f"molecules; residual own-canonical and own-metric hits were both zero. For the bench, the frozen "
    "`metric_identity` (canonical InChIKey-14 + heavy-atom composition) was reapplied to every anchor "
    "before scoring:",
    "",
    "| scenario | input rows | raw self | own canonical | own metric | output rows | queries covered |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for a in R["neighbour_exclusion_audit"]:
    lines.append(f"| {a['scenario']} | {a['input_rows']} | {a['raw_self']} | {a['own_canonical']} | "
                 f"{a['own_metric']} | {a['output_rows']} | {a['queries_with_neighbours']} |")
lines += [
    "",
    "Cold is exactly `an_cold.md`: every `enveda-180` row is absent from the retrieval library. Warm and "
    "cold use `analog_var_neighbors_2ad.parquet` and `an_cold_enveda_neighbors.parquet`, respectively. "
    "No query truth is used to choose α, and no calibration anchor may be any bench molecule.",
    "",
    "### Baseline reconciliation",
    "",
    "| control | frozen | reproduced |",
    "|---|---:|---:|",
]
rec = R["baseline_reconciliation"]
for label, a, b in (
    ("warm pure analogue legacy mrr5", rec["expected_warm_pure_legacy_mrr5"], rec["observed_warm_pure_legacy_mrr5"]),
    ("warm exact-merge legacy mrr5", rec["expected_warm_exact_legacy_mrr5"], rec["observed_warm_exact_legacy_mrr5"]),
    ("spectrum-model full-tier MRR@25", rec["expected_model_mrr25"], rec["observed_model_mrr25"]),
):
    lines.append(f"| {label} | {f(a, 8)} | {f(b, 8)} |")
lines += [
    "",
    "The legacy `mrr5 = 1/(2r)` values are retained only to prove identity with `an_var.md`; all "
    "decision tables below use ordinary reciprocal rank.",
    "",
    "## Calibration: fit the exponent, then stop tuning",
    "",
    "| α | MRR@25 | top-5 | top-25 | median rank |",
    "|---:|---:|---:|---:|---:|",
]
for alpha in R["alphas"]:
    c = R["calibration_curve"][n.tag(alpha)]
    mark = " **(selected)**" if alpha == SEL else ""
    lines.append(f"| {alpha:g}{mark} | {f(c['mrr25'])} | {f(c['top5'], 3)} | {f(c['top25'], 3)} | {med(c)} |")
lines += [
    "",
    "The selected point is a weak reordering, not a recall improvement: calibration top-25 falls from "
    f"{f(R['calibration_curve']['0']['top25'], 3)} to {f(R['calibration_curve'][n.tag(SEL)]['top25'], 3)}. "
    "The rest of the curve is reported to make the sharp chemistry mismatch visible; it was not used "
    "to select a second bench arm.",
    "",
    "## (1) Truth rank in the full PubChem tier",
    "",
    "Ranks are among distinct raw PubChem InChIKey-14 values, exactly as in `an_var.md`. Unranked "
    "queries (no anchors or truth removed by a filter) contribute zero reciprocal rank; medians are "
    "over ranked queries only. Δ is paired against α=0 within the scenario, 4,000 query bootstraps.",
    "",
    "| scenario | arm | ranked | median | top-1 | top-5 | top-25 | MRR@25 | Δ MRR@25 [95% CI] |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for scenario in ("warm", "cold"):
    block = R["scenarios"][scenario]
    b = block["baseline"]["pure"]
    lines.append(f"| {scenario} | shipped α=0 | {b['n_ranked']} | {med(b)} | {f(b['top1'], 3)} | "
                 f"{f(b['top5'], 3)} | {f(b['top25'], 3)} | {f(b['mrr25'])} | — |")
    names = [arm_name(scenario, a) for a in sorted({1.0, SEL})]
    names += [scenario + "_hard_any", scenario + "_hard_halogen", scenario + "_hard_nooxygen"]
    for name in names:
        a = block["arms"][name]
        m = a["pure"]
        label = name.replace(scenario + "_", "")
        lines.append(f"| {scenario} | {label} | {m['n_ranked']} | {med(m)} | {f(m['top1'], 3)} | "
                     f"{f(m['top5'], 3)} | {f(m['top25'], 3)} | {f(m['mrr25'])} | "
                     f"{ci(a['delta_pure_mrr25'])} |")
lines += [
    "",
    "## (2) MRR@25 through the analogue slots",
    "",
    "`Merged MRR@25` scores the truth in the model's 25-key proxy after insertion. `Slot-only RR` "
    "counts only a truth supplied by the analogue channel, at its actual output rank 2/4/6/8/10; it "
    "is zero when the base supplies the truth or no hit occurs. Both deltas are paired against the "
    "shipped α=0 arm.",
    "",
    "| scenario | arm | merged MRR@25 | Δ merged [95% CI] | better / worse | slot-only RR | Δ slot [95% CI] |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for scenario in ("warm", "cold"):
    block = R["scenarios"][scenario]
    b = block["baseline"]
    lines.append(f"| {scenario} | shipped α=0 | {f(b['exact']['mrr25'])} | — | — | "
                 f"{f(b['slot']['mrr25'])} | — |")
    names = [arm_name(scenario, a) for a in sorted({1.0, SEL})]
    names += [scenario + "_hard_any", scenario + "_hard_halogen", scenario + "_hard_nooxygen"]
    for name in names:
        a = block["arms"][name]
        d, ds = a["delta_exact_mrr25"], a["delta_slot_rr"]
        label = name.replace(scenario + "_", "")
        lines.append(f"| {scenario} | {label} | {f(a['exact']['mrr25'])} | {ci(d)} | "
                     f"{d['improved']} / {d['harmed']} | {f(a['slot']['mrr25'])} | {ci(ds)} |")
lines += [
    "",
    "## What the NP score sees on this bench",
    "",
    "| population | truth NP>0 | truth median NP | tier rows NP>0 | halogen truths | no-O truths | either hard-drop | NP failures |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for label, diag in (("calibration", R["calibration_diagnostics"]),
                    ("bench", R["scenarios"]["warm"]["diagnostics"])):
    q = diag["truth_np_quantiles"]
    median = q.get("0.5", q.get(0.5))
    lines.append(f"| {label} | {f(diag['truth_np_positive_frac'], 3)} | {f(median, 3)} | "
                 f"{f(diag['tier_np_positive_frac_mean'], 3)} | {diag['truth_halogen']} | "
                 f"{diag['truth_no_oxygen']} | {diag['truth_hard_any_dropped']} | {diag['np_failed']} |")
lines += [
    "",
    "`hard_any` removes a row if it contains F/Cl/Br/I **or** has no oxygen. The other two rows in the "
    "tables isolate those criteria. A filtered truth cannot be rescued, so the hard-drop count is a "
    "direct cost, not a theoretical caveat.",
    "",
    "## Interpretation and limits",
    "",
    "The plant-extract motivation and this benchmark's chemistry are not the same population. All 160 "
    "calibration truths and 99/100 evaluation truths are `enveda-180`; the repository's prior NP work "
    "describes that source as synthetic. The result therefore tests the requested NP rule on the "
    "mandatory bench, but does not estimate its value on a verified all-natural-product hidden stratum.",
    "",
    "The merged-list base is the frozen v66 spectrum-model tier order, not an actual pipeline "
    "`submission.csv`. This is the same proxy as `an_var.md`; it supports a paired channel comparison, "
    "not a board-point forecast. The analogue order also follows that bench's raw-InChIKey dedupe rather "
    "than claiming to reproduce the notebook's canonical-SMILES dedupe byte for byte. Cold is a "
    "cross-source stress floor, not the expected deployment library.",
    "",
    "## Reproduce",
    "",
    "```bat",
    "py -3.14 -X utf8 analysis/deepseek/an_np_env.py",
    "py -3.14 -X utf8 analysis/deepseek/an_np_nbcheck.py",
    "py -3.14 -X utf8 analysis/deepseek/an_np_smoke.py",
    "py -3.14 -X utf8 analysis/deepseek/an_np.py prepare --n-cal 160",
    "py -3.14 -X utf8 analysis/deepseek/an_np.py calibrate --workers 8",
    "py -3.14 -X utf8 analysis/deepseek/an_np.py bench --workers 6",
    "py -3.14 -X utf8 analysis/deepseek/an_np.py summarize",
    "py -3.14 -X utf8 analysis/deepseek/an_np_report.py",
    "```",
    "",
    f"Measured runtimes: prepare {PRE['wall_secs']:.1f} s, calibration {CAL['wall_secs']:.1f} s, "
    f"warm+cold bench {BENCH['wall_secs']:.1f} s. Per-query rows and all grid arms are in "
    "`work/an_np/{prepare,calibration,bench,results}.json`; calibration anchors are in "
    "`work/an_np/calibration_neighbors.parquet`.",
    "",
    "No Kaggle, web, NIST, push, or submission was used. All newly written files are under "
    "`analysis/deepseek/`.",
]

(HERE := Path(__file__).resolve().parent).joinpath("an_np.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("wrote", HERE / "an_np.md", "verdict", verdict)
