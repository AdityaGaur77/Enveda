"""AN-VETO step 7: exact board arithmetic for the report table.

Prints, for the literal gate, the pooled z1>=4 gate, and the oracle:
  present side (B, bucket-weighted) / absent side (cold A) / board mixture,
  plus fit-test split and a paired bootstrap CI on the test half.
"""
import numpy as np

import an_veto_eval as ev

SABS = 0.388


def board(g, B, Aw, Ac, h=None):
    r = ev.proj(g, B, Aw, Ac, h)
    return r


def boot(g, B, Aw, Ac, h="test", n=4000, seed=0):
    rng = np.random.default_rng(seed)
    Bs = ev.sub(B, h)
    Acs = [p for p in ev.sub(Ac, h) if p["base"] == 0]
    w = ev.wB(Bs)
    dv = np.array([p["d"] if ev.fires(p, g) else 0.0 for p in Bs])
    da = np.array([p["d"] if ev.fires(p, g) else 0.0 for p in Acs])
    ib = rng.integers(0, len(Bs), (n, len(Bs)))
    ia = rng.integers(0, len(Acs), (n, len(Acs)))
    base = float(np.sum(w * dv) + SABS * da.mean())
    # paired: same draw indices for both sides (independent streams is fine;
    # present and absent rows are different molecules, so resample separately)
    samp = dv[ib] @ w + SABS * da[ia].mean(1)
    return base, float(np.quantile(samp, 0.025)), float(np.quantile(samp, 0.975))


def row(name, g, B, Aw, Ac, bootit=True):
    out = {}
    for h in (None, "fit", "test"):
        r = board(g, B, Aw, Ac, h)
        out[h] = r
    print(f"\n{name}   gate: {ev.fmt_gate(g)}")
    r = out[None]
    print(f"  full   present(B, weighted) {r['dB']:+.5f} | absent cold {r['cold_all']:+.5f} "
          f"| absent warm {r['warm_all']:+.5f}")
    print(f"         board cold {r['board_cold']:+.5f} | board warm {r['board_warm']:+.5f}")
    rf, rt = out["fit"], out["test"]
    print(f"  fit    dB {rf['dB']:+.5f}  board cold {rf['board_cold']:+.5f}")
    print(f"  test   dB {rt['dB']:+.5f}  board cold {rt['board_cold']:+.5f}  "
          f"present fires {sum(1 for p in ev.sub(B,'test') if ev.fires(p,g))}")
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        e = ev.evalpop(pop, g)
        print(f"  {nm:3s} fired {e['fired']:3d}/{len(pop):3d}  W/L/T {e['w']}/{e['l']}/{e['t']}  "
              f"r1 {e['r1_before']:.2f}->{e['r1_after']:.2f}  per-fire d {e['d']:+.4f}")
    if bootit:
        b, lo, hi = boot(g, B, Aw, Ac, "test")
        print(f"  test bootstrap (cold, paired) {b:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    return out


def always(B, Aw, Ac):
    print("\nalways-override (no gate) per bench")
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        w = sum(1 for p in pop if p["base"] == 1 and not p["truth_c"])
        win = sum(1 for p in pop if p["truth_c"] and p["base"] != 1)
        per = np.mean([p["d"] for p in pop])
        print(f"  {nm:3s} wins {win:3d} losses {w:3d} / {len(pop):3d}  mean d {per:+.4f}")


def main():
    B = ev.load("an_veto_b_warm.json")
    Aw = ev.load("an_veto_a_warm.json")
    Ac = ev.load("an_veto_a_cold.json")

    always(B, Aw, Ac)
    row("LITERAL  top1>=.90 tan1>=.90 z1>=2", (0.90, 0.90, 2.0, -9.0, 1), B, Aw, Ac)
    row("POOLED   z1>=4 (nanc>=1)", (0.0, 0.0, 4.0, -9.0, 1), B, Aw, Ac)
    row("POOLED   z1>=4 nanc>=2", (0.0, 0.0, 4.0, -9.0, 2), B, Aw, Ac)

    # oracle: fire iff cand is truth
    print("\nORACLE (fire iff candidate==truth)")
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        f = [p for p in pop if p["truth_c"]]
        if nm == "B":
            w = ev.wB(pop)
            d = np.array([p["d"] if p["truth_c"] else 0.0 for p in pop])
            print(f"  B   {len(f)} rows  weighted dB {np.sum(w*d):+.5f}")
        else:
            ab = [p for p in pop if p["base"] == 0]
            da = np.mean([p["d"] if p["truth_c"] else 0.0 for p in ab])
            print(f"  {nm:3s} {len(f)} rows on {len(ab)} absent  SABS*mean {SABS*da:+.5f}")

    # one-row illustration of why the literal gate fires wrong
    print("\nLITERAL GATE FIRES (every bench):")
    g = (0.90, 0.90, 2.0, -9.0, 1)
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        for p in pop:
            if ev.fires(p, g):
                print(f"  {nm} {p['key'][:14]:14s} base={p['base']} cand_truth={p['truth_c']} "
                      f"a_mc={p['a_mc']:.3f} a_tan={p['a_tan']:.3f} top1={p['top1']:.3f} "
                      f"score={p['score']:.3f} b1={p['b1']}")


if __name__ == "__main__":
    main()
