"""AN-TIME: what the analog cell's own budget formula gives at each pipeline end time.

_analog_left(nominal=5400) = 8.75*3600 - elapsed - 300 (grace) - 300 (hard margin) - 5400 (nominal)
budget = max(120, min(5400, left - 900))            # 900 s reserve for merge + write
status 'skipped: session guard' when left < 300
"""
rows = []
for h in (3.0, 3.5, 4.0, 4.5, 5.0, 5.25, 5.33, 5.5, 5.75, 6.0, 6.25, 6.5, 6.75, 7.0, 7.05, 7.25):
    elapsed = h * 3600
    left = 8.75 * 3600 - elapsed - 300.0 - 300.0 - 5400.0
    if left < 300.0:
        status, budget = "skipped (session guard)", 0.0
    else:
        budget = max(120.0, min(5400.0, left - 900.0))
        status = "runs"
    rows.append((h, left, budget, status))
    print(f"pipeline ends {h:4.2f} h -> left {left:8.0f} s -> budget {budget:6.0f} s  {status}")
print()
print("full 5400 s while elapsed <= %.2f h" % ((24600.0 - 5400.0) / 3600.0))
print("guard: last start %.2f h (left >= 300)" % ((25500.0 - 300.0) / 3600.0))
