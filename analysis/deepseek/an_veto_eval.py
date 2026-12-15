"""AN-VETO step 2: does a rare rank-1 override pay?

Reads an_veto_b_warm.json (307 real SIM final-25 lists, present truths) and
an_veto_a_warm.json / an_veto_a_cold.json (analog bench, warm and cold).

Rule family: no inserts; replace output rank 1 by the analog vote's top *new* tier key
(cands[0]), shift the old rank 1 (and everything below) down one, drop base rank 25.
Fire only when a gate on measured evidence passes. Gates are fitted on the fit half
(md5(key) parity, as an_hedge.md) and applied frozen to the test half.

Board shares (budget.md): rank-1 rows 0.440, ranks 2-5 0.0846, ranks 6-25 0.0331,
absent 0.388. The residual 0.054 is left unmodelled (delta 0).

Run: py -3.14 -X utf8 analysis/deepseek/an_veto_eval.py
"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

SHIP = 0.440
S25 = 0.0846
S625 = 0.0331
SABS = 0.388

MC = (0.0, 0.85, 0.90, 0.95)
TAN = (0.0, 0.85, 0.90, 0.95)
Z = (0.0, 1.0, 2.0, 3.0, 4.0)
MARG = (-9.0, 0.05, 0.10, 0.20)
NANC = (1, 2)


def half(key):
    return "fit" if int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2 == 0 else "test"


def is_truth(r, c):
    if "metric" in c:
        return str(c["metric"]) == str(r["truth_id"])
    return str(c["key"]) == str(r["key"])


def prep(r):
    c = r["cands"][0]
    bs = [x for x in r["base_score"] if x is not None and np.isfinite(x)]
    mu = float(np.mean(bs)) if bs else 0.0
    sd = float(np.std(bs)) if bs and np.std(bs) > 1e-9 else 1.0
    b1 = r["base_score"][0] if r["base_score"] and r["base_score"][0] is not None else None
    score = float(c["score"])
    r_base = int(r["truth_rank_base"])
    truth_c = bool(is_truth(r, c))
    if truth_c:
        r_new = 1
    elif r_base == 0:
        r_new = 0
    elif r_base < 25:
        r_new = r_base + 1
    else:
        r_new = 0
    v0 = 1.0 / r_base if 1 <= r_base <= 25 else 0.0
    v1 = 1.0 / r_new if 1 <= r_new <= 25 else 0.0
    return dict(key=str(r["key"]), half=half(r["key"]), base=r_base, truth_c=truth_c,
                d=v1 - v0, win=bool(truth_c and r_base != 1),
                loss=bool(r_base == 1 and not truth_c),
                tie=bool((r_base == 1) == truth_c),
                a_mc=float(c["a_mc"]), a_tan=float(c["a_tan"]), tan1=float(c["tan_top1"]),
                top1=float(r["top1_mc"]), nanc=int(r["n_anchor"]), score=score, b1=b1,
                z1=(score - b1) / sd if b1 is not None else -99.0,
                z=(score - mu) / sd, marg=(score - b1) if b1 is not None else -99.0)


def load(name):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    return [prep(r) for r in d["rows"] if r.get("cands")]


def fires(p, g):
    mc, tan, zmin, marg, nanc = g
    return (p["a_mc"] >= mc and p["a_tan"] >= tan and p["z1"] >= zmin
            and p["marg"] >= marg and p["nanc"] >= nanc)


def gates():
    for mc, tan, zmin, marg, nanc in itertools.product(MC, TAN, Z, MARG, NANC):
        if mc == 0 and tan == 0 and zmin == 0 and marg < 0 and nanc == 1:
            continue
        yield (mc, tan, zmin, marg, nanc)


def wB(pop):
    """board-share weight for each present (B) row; sums to SHIP+S25+S625."""
    n1 = sum(1 for p in pop if p["base"] == 1)
    n25 = sum(1 for p in pop if 2 <= p["base"] <= 5)
    n625 = sum(1 for p in pop if 6 <= p["base"] <= 25)
    w = np.zeros(len(pop))
    for i, p in enumerate(pop):
        if p["base"] == 1 and n1:
            w[i] = SHIP / n1
        elif 2 <= p["base"] <= 5 and n25:
            w[i] = S25 / n25
        elif 6 <= p["base"] <= 25 and n625:
            w[i] = S625 / n625
    return w


def sub(pop, h):
    return pop if h is None else [p for p in pop if p["half"] == h]


def evalpop(pop, g):
    f = [p for p in pop if fires(p, g)]
    if not f:
        return dict(fired=0, w=0, l=0, t=0, d=0.0, r1_before=0.0, r1_after=0.0)
    return dict(fired=len(f), w=sum(p["win"] for p in f), l=sum(p["loss"] for p in f),
                t=sum(p["tie"] for p in f),
                d=float(np.mean([p["d"] for p in f])),
                r1_before=float(np.mean([p["base"] == 1 for p in f])),
                r1_after=float(np.mean([p["truth_c"] for p in f])))


def proj(g, B, Aw, Ac, h=None):
    Bs = sub(B, h)
    Abw = [p for p in sub(Aw, h) if p["base"] == 0]
    Abc = [p for p in sub(Ac, h) if p["base"] == 0]
    dw = evalpop(Abw, g)
    dc = evalpop(Abc, g)
    dw_all = float(np.mean([p["d"] if fires(p, g) else 0.0 for p in Abw])) if Abw else 0.0
    dc_all = float(np.mean([p["d"] if fires(p, g) else 0.0 for p in Abc])) if Abc else 0.0
    w = wB(Bs)
    dv = np.array([p["d"] if fires(p, g) else 0.0 for p in Bs])
    dB = float(np.sum(w * dv))
    return dict(dB=dB, warm=dw, cold=dc, warm_all=dw_all, cold_all=dc_all,
                board_warm=dB + SABS * dw_all, board_cold=dB + SABS * dc_all)


def pick(B, Aw, Ac, objective, h="fit"):
    best = None
    for g in gates():
        r = proj(g, B, Aw, Ac, h)
        obj = r[objective]
        nfire = evalpop(sub(B, h), g)["fired"] + evalpop([p for p in sub(Aw, h) if p["base"] == 0], g)["fired"]
        cand = (-round(obj, 6), nfire, g)
        if best is None or cand < best[0]:
            best = (cand, g, r)
    return best[1], best[2]


def boot_board(g, B, Aw, Ac, h, absent_key, n=4000, seed=0):
    Bs = [p for p in sub(B, h)]
    As = [p for p in sub(Aw if absent_key == "warm" else Ac, h) if p["base"] == 0]
    rng = np.random.default_rng(seed)
    w = wB(Bs)
    dv = np.array([p["d"] if fires(p, g) else 0.0 for p in Bs])
    da = np.array([p["d"] if fires(p, g) else 0.0 for p in As])
    ib = rng.integers(0, len(Bs), (n, len(Bs)))
    ia = rng.integers(0, len(As), (n, len(As)))
    db = dv[ib] @ w / w.sum() * w.sum()          # weighted sum
    da_m = da[ia].mean(1)
    return float(np.sum(w * dv) + SABS * da.mean()), \
        float(np.quantile(db + SABS * da_m, 0.025)), \
        float(np.quantile(db + SABS * da_m, 0.975))


def fmt_gate(g):
    mc, tan, z, marg, nanc = g
    return f"mc>={mc:.2f} tan>={tan:.2f} z1>={z:.1f} marg>={marg:.2f} nanc>={nanc}"


def main():
    B = load("an_veto_b_warm.json")
    Aw = load("an_veto_a_warm.json")
    Ac = load("an_veto_a_cold.json")
    print("B", len(B), "warm", len(Aw), "cold", len(Ac))
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        r = np.array([p["base"] for p in pop], float)
        print(f"  {nm}: base top1 {np.mean(r == 1):.3f} base mrr25 "
              f"{np.mean(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0)):.4f} "
              f"absent {int((r == 0).sum())} cand1 truth {np.mean([p['truth_c'] for p in pop]):.3f}")

    # ---- named gate from the task sheet (variants of 'overwhelming') ----
    named = [(0.90, 0.90, 2.0, -9.0, 1), (0.90, 0.90, 3.0, -9.0, 1),
             (0.90, 0.90, 2.0, 0.10, 1), (0.95, 0.90, 2.0, -9.0, 1),
             (0.90, 0.95, 2.0, -9.0, 1), (0.0, 0.90, 2.0, -9.0, 1)]
    print("\n=== named 'overwhelming evidence' gates (full bench) ===")
    named_out = {}
    for g in named:
        row = {"gate": fmt_gate(g)}
        for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
            row[nm] = evalpop(pop, g)
        row["proj_warm"] = proj(g, B, Aw, Ac, None)["board_warm"]
        row["proj_cold"] = proj(g, B, Aw, Ac, None)["board_cold"]
        named_out[fmt_gate(g)] = row
        e = row["B"]
        print(f"{fmt_gate(g):44s} B fired {e['fired']:3d} W/L/T {e['w']}/{e['l']}/{e['t']} "
              f"Aw fired {row['Aw']['fired']:3d} W/L/T {row['Aw']['w']}/{row['Aw']['l']}/{row['Aw']['t']} "
              f"Ac fired {row['Ac']['fired']:3d} W/L/T {row['Ac']['w']}/{row['Ac']['l']}/{row['Ac']['t']} "
              f"board {row['proj_warm']:+.4f}/{row['proj_cold']:+.4f}")

    # ---- fitted gates ----
    out = dict(named=named_out, fits={})
    for tag, obj in (("present_only", "dB"), ("pooled_warm", "board_warm"),
                     ("pooled_cold", "board_cold")):
        g, rfit = pick(B, Aw, Ac, obj, "fit")
        test = proj(g, B, Aw, Ac, "test")
        full = proj(g, B, Aw, Ac, None)
        bt, lo, hi = boot_board(g, B, Aw, Ac, "test", "cold")
        bw, lo2, hi2 = boot_board(g, B, Aw, Ac, "test", "warm")
        out["fits"][tag] = dict(gate=list(g), gate_s=fmt_gate(g), fit=rfit,
                                test=test, full=full, boot_cold=[bt, lo, hi],
                                boot_warm=[bw, lo2, hi2])
        print(f"\nfit[{tag}] -> {fmt_gate(g)}")
        print(f"  fit:  B d {rfit['dB']:+.4f}  warm d {rfit['warm']['d']:+.4f} "
              f"cold d {rfit['cold']['d']:+.4f}  board {rfit['board_warm']:+.4f}/{rfit['board_cold']:+.4f}")
        print(f"  test: B d {test['dB']:+.4f}  warm d {test['warm']['d']:+.4f} "
              f"cold d {test['cold']['d']:+.4f}  board {test['board_warm']:+.4f}/{test['board_cold']:+.4f}")
        print(f"  test boot cold [{lo:+.4f},{hi:+.4f}]  warm [{lo2:+.4f},{hi2:+.4f}]")
        for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
            e = evalpop(sub(pop, "test"), g)
            print(f"    {nm} test fired {e['fired']} W/L/T {e['w']}/{e['l']}/{e['t']} "
                  f"r1before {e['r1_before']:.3f} r1after {e['r1_after']:.3f} d {e['d']:+.4f}")

    # ---- profiles: fire count / W-L by tan at mc .90, z>=2 ----
    print("\n=== profile: a_tan threshold (mc>=0.90, z1>=2) ===")
    prof = {}
    for tan in (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95):
        g = (0.90, tan, 2.0, -9.0, 1)
        p = {"tan": tan}
        for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
            p[nm] = evalpop(pop, g)
        p["board_cold"] = proj(g, B, Aw, Ac, None)["board_cold"]
        prof[str(tan)] = p
        print(f"tan>={tan:.2f}  B {p['B']['fired']:3d}({p['B']['w']}W/{p['B']['l']}L)  "
              f"Aw {p['Aw']['fired']:3d}({p['Aw']['w']}W/{p['Aw']['l']}L)  "
              f"Ac {p['Ac']['fired']:3d}({p['Ac']['w']}W/{p['Ac']['l']}L)  board_cold {p['board_cold']:+.4f}")
    out["tan_profile"] = prof

    print("\n=== profile: z1 threshold (mc>=0.90, tan>=0.60) ===")
    prof2 = {}
    for z in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        g = (0.90, 0.60, z, -9.0, 1)
        p = {"z": z}
        for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
            p[nm] = evalpop(pop, g)
        prof2[str(z)] = p
        print(f"z>={z:.1f}  B {p['B']['fired']:3d}({p['B']['w']}W/{p['B']['l']}L)  "
              f"Aw {p['Aw']['fired']:3d}({p['Aw']['w']}W/{p['Aw']['l']}L)  "
              f"Ac {p['Ac']['fired']:3d}({p['Ac']['w']}W/{p['Ac']['l']}L)")
    out["z_profile"] = prof2

    (W / "an_veto_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved", W / "an_veto_eval.json")


if __name__ == "__main__":
    main()
