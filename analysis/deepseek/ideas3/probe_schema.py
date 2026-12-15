import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
b = json.load(open(f"{ROOT}/work/r1bench/bench_npc.json"))
print("n molecules", len(b))
m = b[0]
print("mol keys", list(m.keys()))
for k, v in m.items():
    if isinstance(v, (list, dict)):
        print(" ", k, type(v).__name__, len(v))
    else:
        print(" ", k, repr(v)[:120])
print("cand keys", list(m["cands"][0].keys()))
print(json.dumps(m["cands"][0], indent=1)[:800])
print("spectra entry:", json.dumps(m["spectra"][0], indent=1)[:400] if m.get("spectra") else None)
# field inventory across all
keys = set()
ck = set()
sk = set()
nk = set()
for mm in b:
    keys |= set(mm.keys())
    for c in mm["cands"]:
        ck |= set(c.keys())
    for s in mm.get("spectra") or []:
        sk |= set(s.keys())
print("all mol keys", sorted(keys))
print("all cand keys", sorted(ck))
print("all spec keys", sorted(sk))
print("spectra per mol", sorted({len(mm.get("spectra") or []) for mm in b}))
print("n cands", sorted({len(mm["cands"]) for mm in b})[:10])
import collections
print("cand count hist", collections.Counter(len(mm["cands"]) for mm in b).most_common(8))
