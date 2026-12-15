"""Size gate: can this idea move the board enough for anyone to see it?

CASMI26 lesson: 139 of 159 tested changes moved the public board < 2 flips, where the private direction was a
coin flip. Size the idea BEFORE building it.

  python idea_size.py --n-public 125 --n-private 275 --bucket 0.08 --fix 0.4 --hurt-share 0.10 --hurt 0.05 --gain 0.5
    --bucket      share of test items in the error bucket the idea targets (from your validation error table)
    --fix         share of that bucket the idea fixes (use 1.0 for the ORACLE ceiling)
    --hurt-share  share of items the idea touches that are currently right; --hurt = share of those it breaks
    --gain        score gained per fixed item in units of a full flip (MRR: rank 2->1 = 0.5, absent->1 = 1.0)
    --shrink      expected optimism of your bench (default 0.5: CASMI26 bench GOs averaged ~0 on private)
  python idea_size.py --selftest
"""
import argparse, sys


def size(n, bucket, fix, hurt_share, hurt, gain, shrink):
    net = n * (bucket * fix - hurt_share * hurt) * gain
    return net, net * shrink


def verdict(flips):
    a = abs(flips)
    return "VISIBLE (3+ flips)" if a >= 3 else "WEAK (2-3 flips)" if a >= 2 else "INVISIBLE (< 2 flips): not worth a slot"


def main(a):
    for name, n in (("public", a.n_public), ("private", a.n_private)):
        if not n:
            continue
        raw, exp = size(n, a.bucket, a.fix, a.hurt_share, a.hurt, a.gain, a.shrink)
        oracle, _ = size(n, a.bucket, 1.0, 0.0, 0.0, 1.0, 1.0)
        print(f"{name:7s} n={n}: oracle ceiling {oracle:5.1f} flips | as priced {raw:+5.1f} | after shrink {exp:+5.1f} "
              f"-> {verdict(exp)}")
    if size(a.n_public, a.bucket, 1.0, 0, 0, 1, 1)[0] < 3:
        print("STOP: even a perfect fix of this bucket is under 3 public flips. Pick a bigger bucket or a model-level idea.")


def selftest():
    raw, exp = size(125, 0.08, 0.4, 0.10, 0.05, 0.5, 0.5)
    assert abs(raw - 125 * (0.032 - 0.005) * 0.5) < 1e-9 and abs(exp - raw / 2) < 1e-9
    assert verdict(1.9).startswith("INVISIBLE") and verdict(2.5).startswith("WEAK") and verdict(-3.2).startswith("VISIBLE")
    assert size(125, 0.02, 1, 0, 0, 1, 1)[0] == 2.5       # a 2% bucket can never be visible on a 125-item board
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    p = argparse.ArgumentParser()
    p.add_argument("--n-public", type=int, required=True); p.add_argument("--n-private", type=int, default=0)
    p.add_argument("--bucket", type=float, required=True); p.add_argument("--fix", type=float, required=True)
    p.add_argument("--hurt-share", type=float, default=0.0); p.add_argument("--hurt", type=float, default=0.0)
    p.add_argument("--gain", type=float, default=1.0); p.add_argument("--shrink", type=float, default=0.5)
    main(p.parse_args())
