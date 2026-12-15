"""Verify the five ranked one-change pairs on kozykappa (kz).

Each `old` must occur exactly once in kz's code cells; each `new` must occur zero times, so the edit is
unambiguous and actually changes something.

Run: py -3.11 -I -X utf8 analysis/deepseek/p514_pairs.py
"""
import json
from pathlib import Path

KZ = Path(r"C:\Users\adity\Downloads\Enveda\ref_notebooks\p514"
          r"\casmi26-0-514-exp355-ice-gl-guarded-h1n1\casmi26-0-514-exp355-ice-gl-guarded-h1n1.ipynb")

OLD = "[0.5, 0.5], top_n=25, min_covered=2)"
NEW = {
    "T1 [0.65, 0.65] balanced, sum 1.3": "[0.65, 0.65], top_n=25, min_covered=2)",
    "T2 [0.5, 0.85] GL-heavy, sum 1.35": "[0.5, 0.85], top_n=25, min_covered=2)",
    "T3 [0.5, 1.0]  GL-heavy, sum 1.5": "[0.5, 1.0], top_n=25, min_covered=2)",
    "T4 [0.5, 1.25] GL override, sum 1.75": "[0.5, 1.25], top_n=25, min_covered=2)",
    "T5 [0.35, 0.65] reweight only, sum 1.0": "[0.35, 0.65], top_n=25, min_covered=2)",
}


def main() -> None:
    nb = json.loads(KZ.read_text(encoding="utf-8"))
    cells = [("".join(c.get("source", "")), i)
             for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    total = sum(s.count(OLD) for s, _ in cells)
    where = [(i, s.count(OLD)) for s, i in cells if OLD in s]
    print(f"kz: {len(cells)} code cells, {sum(len(s) for s, _ in cells)} chars")
    print(f"old {OLD!r}")
    print(f"  occurrences {total}, notebook cells {where} -> {'OK' if total == 1 else 'FAIL'}")
    ok = total == 1
    for tag, new in NEW.items():
        present = sum(s.count(new) for s, _ in cells)
        ok = ok and new != OLD and present == 0
        print(f"  {tag:38s} new-count {present} (must be 0) {'OK' if present == 0 else 'FAIL'}")
    print(f"distinct new strings: {len(set(NEW.values()))}/{len(NEW)}")
    print("ALL PAIRS VALID:", ok and len(set(NEW.values())) == len(NEW))


if __name__ == "__main__":
    main()
