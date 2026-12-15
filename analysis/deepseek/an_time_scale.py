"""AN-TIME: project the measured parts to the 400-molecule hidden rerun.

Inputs:  work/an_time_parts.json  (measured on 100 visible molecules)
         work/an_time_e2e_100.json (optional; end-to-end cross-check)
Output:  serial and 4-worker totals, their share of the budget the cell computes, and the
         slowdown factor Kaggle would need to blow that budget.
"""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
P = json.loads((WORK / "an_time_parts.json").read_text(encoding="utf-8"))["timings"]

N_MOL = 400
N_TASKS = 391              # molecules with a [M+H]+/[M-H]- spectrum group (1152/1213 rows)
SCORE_PER_TASK = P["score_100"]["secs_per_task"]
MERGE_PER_MOL = P["merge_parse"]["secs_per_molecule"]

# edges: 50 queries 15.4 s, 98 queries 29.8 s -> 0.300 s/query + 0.4 s fixed
EDGES_FIXED, EDGES_PER_Q = 0.4, 0.300

lib = P["load_library"]["secs"]
bspec = P["build_spectra"]["secs"] * N_MOL / 100.0
edges = EDGES_FIXED + EDGES_PER_Q * N_TASKS
score_serial = SCORE_PER_TASK * N_TASKS
merge = MERGE_PER_MOL * N_MOL

serial = bspec + lib + edges + score_serial + merge
par4 = bspec + lib + edges + score_serial / 4.0 + merge

print(f"measured: library {lib:.0f} s, score {SCORE_PER_TASK:.2f} s/task, "
      f"merge {MERGE_PER_MOL * 1000:.1f} ms/molecule, edges 0.298 s/query")
print(f"projection for {N_MOL} molecules / {N_TASKS} tasks:")
print(f"  build_spectra {bspec:6.1f} s")
print(f"  load_library  {lib:6.1f} s   (fixed)")
print(f"  raw edges     {edges:6.1f} s")
print(f"  scoring       {score_serial:6.1f} s serial / {score_serial / 4:6.1f} s with 4 workers")
print(f"  merge         {merge:6.1f} s")
print(f"  TOTAL         {serial:6.1f} s serial / {par4:6.1f} s with 4 workers")
print()
for budget, label in ((5400, "3-5 h pipeline, cell gets its full nominal budget"),
                      (3000, "pipeline ends 6.0 h"),
                      (1200, "pipeline ends 6.5 h")):
    print(f"budget {budget:5d} s ({label}): serial {serial / budget:5.1%}, 4 workers {par4 / budget:5.1%}")
print()
print(f"headroom: 4 workers fits {5400 / par4:.1f}x, {3000 / par4:.1f}x at 3000 s, {1200 / par4:.1f}x at 1200 s")
print(f"serial fits {5400 / serial:.1f}x, {3000 / serial:.1f}x, {1200 / serial:.1f}x")

e2e = WORK / "an_time_e2e_100.json"
if e2e.is_file():
    E = json.loads(e2e.read_text(encoding="utf-8"))
    a = E["audit"]
    print("\nend-to-end 100 molecules (serial score stage):", E["wall_s"], "s")
    print("  audit:", {k: a.get(k) for k in ("molecules", "with_anchors", "raw_edges", "windows_scored",
                                            "changed", "changed_frac", "elapsed_s")})
    print("  merge share:", round(a["elapsed_s"] - lib - edges - score_serial / 4 - bspec, 1), "s")
