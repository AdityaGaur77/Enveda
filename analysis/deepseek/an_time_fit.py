"""AN-TIME: how late can the pipeline finish and still leave the analog cell enough budget?

Measured (100 visible molecules, 4 forked workers available on Linux, local Ryzen 7 7730U):
  library 268 s, edges 118 s (391 queries), score 6.03 s/task (391 tasks), merge 6.5 s.

The cell's own budget:
  left   = 8.75*3600 - elapsed - 600 - 5400
  budget = max(120, min(5400, left - 900))          (900 s merge/write reserve)
  skipped when left < 300                            (elapsed > 7.0 h)

Prints, per effective speedup (4 fork workers on 4 vCPU, 2.5 = 4 threads on 2 physical cores,
1 = serial fallback), the wall time and the latest pipeline end that still fits.
"""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
P = json.loads((ROOT / "analysis/deepseek/work/an_time_parts.json").read_text(encoding="utf-8"))["timings"]

N_MOL, N_TASKS = 400, 391
SCORE = P["score_100"]["secs_per_task"]          # 6.03 s/task, 4 threads contended
LIB = P["load_library"]["secs"]                   # 268 s, 342k entries
EDGES = 0.4 + 0.300 * N_TASKS                     # 118 s for 391 queries
MERGE = P["merge_parse"]["secs_per_molecule"] * N_MOL
BSPEC = P["build_spectra"]["secs"]                # 0.4 s at 400 molecules
FIXED = BSPEC + LIB + EDGES + MERGE


def budget(elapsed_h):
    left = 8.75 * 3600 - elapsed_h * 3600 - 600 - 5400
    if left < 300:
        return 0.0
    return max(120.0, min(5400.0, left - 900.0))


def latest_elapsed(need):
    lo, hi = 0.0, 7.0
    if need > budget(lo):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if budget(mid) >= need:
            lo = mid
        else:
            hi = mid
    return lo


rows = []
for speedup in (4.0, 3.0, 2.5, 2.0, 1.0):
    total = FIXED + SCORE * N_TASKS / speedup
    rows.append(dict(speedup=speedup, total_s=round(total),
                     pct_of_5400=round(total / 5400, 3),
                     max_elapsed_h=None if latest_elapsed(total) is None else round(latest_elapsed(total), 2)))

print(f"fixed cost {FIXED:.0f} s (library {LIB:.0f}, edges {EDGES:.0f}, merge {MERGE:.1f}, spectra {BSPEC:.1f})")
print(f"scoring    {SCORE * N_TASKS:.0f} s serial -> /4 = {SCORE * N_TASKS / 4:.0f} s\n")
print(f"{'speedup':>8} {'total':>8} {'% of 5400 s':>12} {'latest pipeline end':>20} {'verdict':>10}")
for r in rows:
    fit = "FITS" if r["total_s"] <= 5400 else "NO"
    hard = "late" if r["max_elapsed_h"] is not None and r["max_elapsed_h"] >= 5.33 else ""
    print(f"{r['speedup']:8.1f} {r['total_s']:7d}s {r['pct_of_5400']:11.1%} "
          f"{('%.2f h' % r['max_elapsed_h']) if r['max_elapsed_h'] else 'never':>20} {fit + (' ' + hard if hard else ''):>10}")

print("\nKaggle penalty scenarios (4 fork workers):")
for k in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
    total = (FIXED + SCORE * N_TASKS / 4) * k
    print(f"  x{k:<4} -> {total:6.0f} s  ({total / 5400:5.1%} of full budget)  "
          f"latest pipeline end {latest_elapsed(total):.2f} h")

print("\nCell budget vs pipeline end:")
for h in (3.0, 4.0, 5.0, 5.33, 5.5, 5.75, 6.0, 6.25, 6.5, 6.75, 7.0):
    print(f"  {h:4.2f} h -> {budget(h):5.0f} s")

json.dump(rows, open(ROOT / "analysis/deepseek/work/an_time_fit.json", "w"), indent=2)
