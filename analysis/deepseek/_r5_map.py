"""Cell-level map for p524 -> p531s / p531m: index, sha1, first line, and equal-cell mapping."""
import hashlib, json, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path("C:/Users/adity/Downloads/Enveda")
NB = {
    "p524": ROOT / "kaggle/p524/casmi26-p524.ipynb",
    "p531s": ROOT / "kaggle/p531s/casmi26-p531s.ipynb",
    "p531m": ROOT / "kaggle/p531m/casmi26-p531m.ipynb",
}


def cells(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        out.append((i, c["cell_type"], len(src), hashlib.sha1(src.encode("utf-8")).hexdigest()[:10],
                    src.splitlines()[0][:70] if src.splitlines() else ""))
    return out


maps = {k: cells(v) for k, v in NB.items()}
for k, v in maps.items():
    print(f"== {k}: {len(v)} cells")

for other in ("p531s", "p531m"):
    print(f"\n== mapping p524 -> {other} (equal sha only)")
    shas = {h: i for i, _, _, h, _ in maps[other]}
    for i, t, n, h, first in maps["p524"]:
        j = shas.get(h)
        tag = f"= {other}[{j}]" if j is not None else "CHANGED/DELETED"
        print(f"  p524[{i:2d}] {t:8s} len={n:6d} {h} -> {tag}")
    print(f"-- cells in {other} with no p524 twin:")
    p524shas = {h for _, _, _, h, _ in maps["p524"]}
    for i, t, n, h, first in maps[other]:
        if h not in p524shas:
            print(f"  {other}[{i:2d}] {t:8s} len={n:6d} {h} :: {first}")

# p531s vs p531m
print("\n== p531s vs p531m code-cell sha comparison")
s31 = {h: i for i, t, _, h, _ in maps["p531s"] if t == "code"}
for i, t, n, h, first in maps["p531m"]:
    if t == "code":
        print(f"  p531m[{i:2d}] {h} len={n:6d} :: {first[:60]} -> twin p531s[{s31.get(h)}]" if h in s31
              else f"  p531m[{i:2d}] {h} len={n:6d} :: {first[:60]} -> NO TWIN")
