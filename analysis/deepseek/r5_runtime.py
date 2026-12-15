"""Measured CPU throughput of the four-scorer fusion, and the 400-molecule projection.

Throughput comes from the depth-300 run (150 queries): total scored candidates / wall seconds
on 16 threads (4 workers x 4 torch threads). Projection = 400 molecules x depth candidates.

Usage: python analysis/deepseek/r5_runtime.py
"""
import pandas as pd

WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
S = pd.read_pickle(WORK + "/r5_scores_300.pkl")
T = pd.DataFrame(S["meta"]["timings"].values())
cand = int(T.n.sum())
wall = float(S["meta"]["wall"])
rate = cand / wall
print("depth-300 run: %d queries, %d candidates, %.0f s wall on 16 threads" % (len(T), cand, wall))
print("throughput %.2f candidates/s ; %.1f s per 1000 candidates (machine)" % (rate, 1000.0 / rate))
for c in ("tprep", "t_v10", "t_v9", "t_cp", "t_v11", "t_san", "total"):
    print("  %-6s median %6.1f s / 1000 cand   mean %6.1f" % (
        c, 1000 * (T[c] / T.n.clip(lower=1)).median(), 1000 * (T[c] / T.n.clip(lower=1)).mean()))
print("per-query median total %.0f s at median n=%d" % (T.total.median(), T.n.median()))
print()
for d in (100, 300, 1000):
    secs = 400 * d / rate
    print("depth %4d: 400 x %4d = %6d candidates -> %7.0f s = %.2f h  (%s the 9 h limit)" % (
        d, d, 400 * d, secs, secs / 3600.0, "under" if secs / 3600.0 < 9 else "OVER"))
# san-only for reference
print("\nsanpier alone: %.1f s for 400 x 300 = %.2f h" % (
    (T.t_san / T.n.clip(lower=1)).median() * 400 * 300 / 1000.0,
    (T.t_san / T.n.clip(lower=1)).median() * 400 * 300 / 1000.0 / 3600.0))
