"""Warm diagnostics: where does the fragment arm change the 5-slot outcome?"""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_frag_warm2.json").read_text())
rows = d["rows"]


def col(r, c):
    v = r.get(c)
    return 10 ** 6 if v is None else v


for arm in ("hybrid", "frag_mean", "gate"):
    a = [col(r, f"rank_m5_{arm}") for r in rows]
    b = [col(r, "rank_m5_amean") for r in rows]

    def m(r):
        return 1 / (2 * max(r, 1)) if r <= 5 else 0.0

    gain = sum(1 for x, y in zip(a, b) if m(x) > m(y))
    harm = sum(1 for x, y in zip(a, b) if m(x) < m(y))
    print(f"{arm:10s} vs amean: gain {gain:3d} tasks  harm {harm:3d}  tie {100 - gain - harm:3d}")

# conditional on truth being outside the top 5 for the deployed arm: can fragments pull it in?
for arm in ("hybrid", "frag_mean"):
    a = [col(r, f"rank_m5_{arm}") for r in rows]
    b = [col(r, "rank_m5_amean") for r in rows]
    out = [i for i, y in enumerate(b) if y > 5]
    pulled = [i for i in out if a[i] <= 5]
    print(f"{arm:10s}: truth outside deployed top5 ({len(out)}) -> pulled into top5: {len(pulled)}")

ef = [r.get("expl_frac", 0.0) for r in rows]
print("explained share: mean %.3f median %.3f min %.3f" % (sum(ef) / len(ef), sorted(ef)[50], min(ef)))
