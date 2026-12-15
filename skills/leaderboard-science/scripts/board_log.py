"""Log one board result against its base and label it TIE / WEAK / SIGNAL in flips.

A flip = one hidden item moving into or out of rank 1 = 1/n_public on MRR-like metrics.
  python board_log.py add --log board_log.csv --name p531wcg --base p531wcap --public 0.531 --base-public 0.543 --n-public 125
  python board_log.py add ... --private 0.373 --base-private 0.373 --n-private 275   (after the comp, to learn)
  python board_log.py show --log board_log.csv
  python board_log.py --selftest
"""
import argparse, csv, os, sys, tempfile

FIELDS = ["name", "base", "public", "base_public", "flips", "verdict", "private", "base_private", "private_flips", "note"]


def verdict(delta, n):
    f = delta * n
    a = abs(f)
    if a < 2:
        return f, "TIE"
    word = "WEAK" if a < 3 else "SIGNAL"
    return f, f"{word} {'+' if f > 0 else '-'}"


def add(a):
    f, v = verdict(a.public - a.base_public, a.n_public)
    row = dict(name=a.name, base=a.base, public=a.public, base_public=a.base_public, flips=round(f, 1), verdict=v,
               private="", base_private="", private_flips="", note=a.note or "")
    if a.private is not None and a.base_private is not None:
        row.update(private=a.private, base_private=a.base_private,
                   private_flips=round((a.private - a.base_private) * a.n_private, 1))
    new = not os.path.exists(a.log)
    with open(a.log, "a", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    msg = f"{a.name} vs {a.base}: {row['flips']:+} flips -> {v}"
    if v == "TIE":
        msg += "  (write it as a tie; build no rule on it)"
    print(msg)
    return v


def show(a):
    for r in csv.DictReader(open(a.log, encoding="utf8")):
        print(f"{r['name']:<24} {r['verdict']:<9} {r['flips']:>6} flips  private {r['private_flips'] or '-'}  {r['note']}")


def selftest():
    assert verdict(0.008, 125)[1] == "TIE"
    assert verdict(-0.012, 125)[1] == "TIE"          # 1.5 flips: the ftA 'loss'
    assert verdict(0.02, 125)[1] == "WEAK +"
    assert verdict(-0.064, 125)[1] == "SIGNAL -"     # p524pop
    d = tempfile.mkdtemp()
    ns = argparse.Namespace(log=os.path.join(d, "l.csv"), name="x", base="b", public=0.531, base_public=0.543,
                            n_public=125, private=0.373, base_private=0.373, n_private=275, note="")
    assert add(ns) == "TIE"
    assert list(csv.DictReader(open(ns.log, encoding="utf8")))[0]["private_flips"] == "0.0"
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("add")
    s.add_argument("--log", required=True); s.add_argument("--name", required=True); s.add_argument("--base", required=True)
    s.add_argument("--public", type=float, required=True); s.add_argument("--base-public", type=float, required=True)
    s.add_argument("--n-public", type=int, required=True)
    s.add_argument("--private", type=float); s.add_argument("--base-private", type=float)
    s.add_argument("--n-private", type=int, default=0); s.add_argument("--note")
    s2 = sub.add_parser("show"); s2.add_argument("--log", required=True)
    a = p.parse_args()
    add(a) if a.cmd == "add" else show(a)
