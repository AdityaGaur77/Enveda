"""R5 control: random-jitter floor for the p524 -> p531 arms (same lambda grid as ideas3).

Bench: work/r1bench/bench_npc.json. Baseline composite z(sc)+z(gl)+z(pop) (the project's bench composite).
Jitter: per-molecule gaussian noise z-scored, added with weight lambda, grid identical to ideas3/random_control.py,
300 draws (>=100), lambda selected on the md5 fit half, reported on the test half.
Extra: rank-1 flip calibration, so a board gain of "+0.004 = one rank-1 flip" can be compared with the noise floor.
"""
import hashlib, json, sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
D = f"{ROOT}/work/r1bench"
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]
DRAWS = 300
BOARD_MOLS = 125          # public board covers ~125 of the 400 hidden molecules

bench = json.load(open(f"{D}/bench_npc.json"))
nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))
gl = json.load(open(f"{D}/scores_glacier_ftA_bench_npc.json"))


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def mrr25(s, y):
    s = np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    t = np.where(np.asarray(y) == 1)[0]
    r = ranks[t[0]]
    return 0.0 if r > 25 else 1.0 / r


mols = []
for m in bench:
    s = nn.get(m["mid"])
    gm = gl.get(m["mid"]) or {}
    if not s or not gm:
        continue
    cs = [c for c in m["cands"] if c["key"] in s]
    if len(cs) < 2 or not any(c["truth"] for c in cs):
        continue
    sc = np.array([s[c["key"]][2] for c in cs])
    pop = np.array([c["pop"] for c in cs])
    glv = np.array([gm.get(c["smiles"], np.nan) for c in cs])
    if not np.isfinite(glv).any():
        continue
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
    y = np.array([int(c["truth"]) for c in cs])
    mols.append(dict(mid=m["mid"], fused=z(sc) + z(glf) + z(pop), y=y, h=half(m["mid"])))

base = np.array([mrr25(r["fused"], r["y"]) for r in mols])
fitmask = np.array([r["h"] == "fit" for r in mols])
print(f"molecules used {len(mols)}  fit {int(fitmask.sum())}  test {int((~fitmask).sum())}")
print(f"baseline MRR@25 all {base.mean():.5f}  fit {base[fitmask].mean():.5f}  test {base[~fitmask].mean():.5f}")

# truth rank per molecule (for the flip calibration)
truth_rank = []
for r in mols:
    sc = r["fused"].copy()
    ti = int(np.where(r["y"] == 1)[0][0])
    truth_rank.append(ti)


def rank_of_truth(s, y):
    s = np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    ti = int(np.where(np.asarray(y) == 1)[0][0])
    return int(np.where(order == ti)[0][0]) + 1


rng = np.random.default_rng(0)
test_fixed, test_sel, fit_sel = [], [], []
flip_rate, improve_rate = [], []
lam_hist = {}
r1_cross = []          # per draw: (n molecules whose truth rank crosses rank 1, signed dMRR of those molecules)
for rep in range(DRAWS):
    d = np.zeros((len(mols), len(GRID)))
    flips = np.zeros(len(GRID), dtype=int)
    improves = np.zeros(len(GRID), dtype=int)
    cross = np.zeros((len(GRID), 2))   # k: (count, signed dMRR) for truth rank crossing rank 1
    for i, r in enumerate(mols):
        sig = z(rng.normal(size=len(r["y"])))
        for k, lam in enumerate(GRID):
            s2 = r["fused"] + lam * sig
            d[i, k] = mrr25(s2, r["y"]) - base[i]
            if lam > 0:
                r0 = rank_of_truth(r["fused"], r["y"])
                r1 = rank_of_truth(s2, r["y"])
                if r1 != r0:
                    flips[k] += 1
                    if r1 < r0:
                        improves[k] += 1
                if (r0 == 1) != (r1 == 1):
                    cross[k, 0] += 1
                    cross[k, 1] += d[i, k]
    fit = d[fitmask].mean(0)
    test = d[~fitmask].mean(0)
    k = int(np.argmax(fit))
    fit_sel.append(fit[k])
    test_sel.append(test[k])
    lam_hist[GRID[k]] = lam_hist.get(GRID[k], 0) + 1
    test_fixed.append(test[GRID.index(0.05)])
    flip_rate.append(flips / max(int((~fitmask).sum()), 1))
    improve_rate.append(improves / max(int((~fitmask).sum()), 1))
    r1_cross.append(cross)

for name, v in (("test@lam0.05", test_fixed), ("selected-lam fit", fit_sel), ("selected-lam test", test_sel)):
    v = np.array(v)
    print(f"{name:20s}: mean {v.mean():+.5f}  p50 {np.percentile(v,50):+.5f}  "
          f"p95 {np.percentile(v,95):+.5f}  share>=+0.0039 {(v>=0.0039).mean():.3f}")

fr = np.array(flip_rate)
im = np.array(improve_rate)
k05 = GRID.index(0.05)
print(f"fit-selected lambda counts: {lam_hist}")
print(f"jitter lam=0.05 test half: mean truth-rank flips {fr[:,k05].mean()*100:.3f}% of molecules "
      f"(= {fr[:,k05].mean()*BOARD_MOLS:.2f} flips per {BOARD_MOLS} board molecules), "
      f"improving {im[:,k05].mean()*100:.3f}% (= {im[:,k05].mean()*BOARD_MOLS:.2f} per {BOARD_MOLS})")
print(f"fit-selected draw: mean flips {fr.mean(axis=0).max()*100:.3f}% max over grid, "
      f"improving {im.mean(axis=0).max()*100:.3f}% max over grid")
# how many draws produce at least one improvement on a 125-molecule board slice
print(f"P(draw has >=1 improving flip on {BOARD_MOLS} molecules) at lam=0.05: "
      f"{(im[:,k05]*BOARD_MOLS >= 1).mean():.3f}; >=1 any flip: {(fr[:,k05]*BOARD_MOLS >= 1).mean():.3f}")

# rank-1 crossings only: the board unit that matters (one net rank-1 flip ~ +0.004 on 125 public molecules)
cr = np.array(r1_cross)                    # (draws, grid, 2)
n_test = int((~fitmask).sum())
for k, lam in enumerate(GRID):
    if lam == 0:
        continue
    cnt = cr[:, k, 0] / n_test * BOARD_MOLS
    gain = cr[:, k, 1] / n_test          # board-scale MRR delta (test-half mean dMRR)
    print(f"lam={lam:4.2f}: truth rank-1 crossings per {BOARD_MOLS} molecules mean {cnt.mean():.2f} "
          f"(p95 {np.percentile(cnt,95):.2f}); MRR from those crossings mean {gain.mean():+.5f} "
          f"p95 {np.percentile(gain,95):+.5f}; share of draws with crossing gain >= +0.004 {(gain>=0.004).mean():.3f}")
