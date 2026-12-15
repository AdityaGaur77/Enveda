"""Verify the ARMS candidate edits on kaggle/p514-kz (and ref kz).

Every `old` must occur exactly once across the code cells; every `new` zero times.

Run: py -3.14 -X utf8 analysis/deepseek/arms_pairs.py
"""
import json
from pathlib import Path

NB = Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb")

PAIRS = {
    # the one proposed arm
    "P1 APRIOR _AP_KEEP1 True->False": (
        "_AP_KEEP1 = True        # True: rank 1 never changes (ranks 2-25 re-ordered only)",
        "_AP_KEEP1 = False       # False: rank 1 may change; _AP_PROTECT keeps library-backed leaders",
    ),
    # live ties from the 78-arm table (measured +0.000, reported not proposed)
    "T2 VT kmax 1->2": ("'kmax': 1,", "'kmax': 2,"),
    "T3 VT c1 1.5->1.25": ("'c1': 1.5,", "'c1': 1.25,"),
    "T4 extlib TAU 0.80->0.75": ("TAU = 0.80", "TAU = 0.75"),
    "T5 K_PEAKS 4->3": ("K_PEAKS = 4", "K_PEAKS = 3"),
    "T6 LIB_TAU 0.90->0.95": ("LIB_TAU = 0.90", "LIB_TAU = 0.95"),
    "T7 POP_W/SPEC_W 0.12->0.10": ("POP_W, SPEC_W, NP_W = 0.12, 0.12, 0.12",
                                  "POP_W, SPEC_W, NP_W = 0.10, 0.10, 0.12"),
}

# values that are already in kz (so the matching arm is baked, no test)
BAKED = {
    "TAU = 0.80": 1,
    "LIB_HIT_GATE = 0.78": 1,
    "K_PEAKS = 4": 1,
    "LIB_TAU = 0.90": 1,
    "_NNET_LAM = 0.35": 1,
    "_NNET_LOCK1 = True": 1,
    "_NNET_ARM = \"D\"": 1,
    "VARIANT = 'CUSTOM'": 1,
    "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)": 1,
    "'c1': 1.5,": 1,
    "'kmax': 1,": 1,
    "'c': 1.0,": 1,
    "'fill': [3, 8]": 1,
    "_AP_KEEP1 = True": 1,
}


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = [("".join(c.get("source", "")), i)
             for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    print(f"{NB.name}: {len(cells)} code cells, {sum(len(s) for s, _ in cells):,} chars")

    ok_all = True
    for name, (old, new) in PAIRS.items():
        total = sum(s.count(old) for s, _ in cells)
        where = [(i, s.count(old)) for s, i in cells if old in s]
        present = sum(s.count(new) for s, _ in cells)
        # NB: kmax/c1/TAU short strings can occur once each; require exactly 1 old, 0 new
        ok = total == 1 and present == 0
        ok_all &= ok
        print(f"\n{name}\n  old={old!r}\n  new={new!r}\n  old x{total} cells {where}; new x{present} -> {'OK' if ok else 'FAIL'}")

    print("\nbaked values (must each occur once):")
    for s, want in BAKED.items():
        got = sum(c.count(s) for c, _ in cells)
        print(f"  {s!r:55s} x{got} {'OK' if got == want else 'FAIL'}")
        ok_all &= got == want

    print("\nALL CANDIDATE PAIRS VALID:", ok_all)


if __name__ == "__main__":
    main()
