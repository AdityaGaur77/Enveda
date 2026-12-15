"""AN_SWAP addendum: weak/strong split at margin 0 (the rule as proposed) + fires' GL-margin profile."""
import hashlib
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"C:/Users/adity/Downloads/Enveda"
D = f"{ROOT}/work/r1bench"


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def half_of(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


bench = json.load(open(f"{D}/bench_npc.json"))
nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))
out = {}
for tag in ("stock", "ftA"):
    gl = json.load(open(f"{D}/scores_glacier_{tag}_bench_npc.json"))
    rows = []
    for m in bench:
        s = nn.get(m["mid"])
        if not s:
            continue
        gm = gl.get(m["mid"]) or {}
        if not gm:
            continue
        cs = [c for c in m["cands"] if c["key"] in s]
        if len(cs) < 2 or not any(c["truth"] for c in cs):
            continue
        sc = np.array([s[c["key"]][2] for c in cs], float)
        cos = np.array([s[c["key"]][0] for c in cs], float)
        pop = np.array([c["pop"] for c in cs], float)
        glv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
        if not np.isfinite(glv).any():
            continue
        glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
        smis = [c["smiles"] for c in cs]
        truth_i = next(i for i, c in enumerate(cs) if c["truth"])
        fused = z(sc) + z(glf) + z(pop)
        order_f = sorted(range(len(cs)), key=lambda i: (-fused[i], smis[i]))
        order_e = sorted(range(len(cs)), key=lambda i: (-sc[i], smis[i]))
        e_rank = {i: r for r, i in enumerate(order_e)}
        r1, r2 = order_f[0], order_f[1]
        if not (np.isfinite(glv[r1]) and np.isfinite(glv[r2])):
            continue
        if not ((glv[r2] - glv[r1] > 0.0) and (e_rank[r2] < e_rank[r1])):
            continue
        rows.append(dict(mid=m["mid"], half=half_of(m["mid"]), margin=float(glv[r2] - glv[r1]),
                         weak=(float(cos.max()) < 0.825 and all(sp.get("mode") == "positive" for sp in m["spectra"])),
                         W=(r2 == truth_i), L=(r1 == truth_i)))
    print(f"===== {tag}: margin-0 fires with both top-2 GL-scored: {len(rows)} =====")
    for name, sel in (("weak", [r for r in rows if r["weak"]]),
                      ("strong", [r for r in rows if not r["weak"]])):
        w = sum(r["W"] for r in sel)
        l = sum(r["L"] for r in sel)
        n_all = 549 if name == "weak" else 106
        print(f"  {name:6s}: fires {len(sel):3d}  W {w:3d}  L {l:3d}  dMRR {(w-l)*0.5/n_all:+.4f} "
              f"(denominator = weak/strong population)")
    mg = np.array([r["margin"] for r in rows])
    wts = np.array([1.0 if r["W"] else (-1.0 if r["L"] else 0.0) for r in rows])
    print("  fires by GL-margin bucket (W-L over fires):")
    for lo, hi in ((0.0, 0.01), (0.01, 0.03), (0.03, 0.05), (0.05, 0.10), (0.10, 2.0)):
        k = (mg >= lo) & (mg < hi)
        print(f"    [{lo:.2f},{hi:.2f}): fires {int(k.sum()):3d}  W {int((wts[k] > 0).sum()):3d}  "
              f"L {int((wts[k] < 0).sum()):3d}")
    out[tag] = dict(n_fires=len(rows),
                    weak=dict(fires=len([r for r in rows if r["weak"]]),
                              W=int(sum(r["W"] for r in rows if r["weak"])),
                              L=int(sum(r["L"] for r in rows if r["weak"]))),
                    strong=dict(fires=len([r for r in rows if not r["weak"]]),
                                W=int(sum(r["W"] for r in rows if not r["weak"])),
                                L=int(sum(r["L"] for r in rows if not r["weak"]))))
jpath = f"{ROOT}/analysis/deepseek/work/an_swap_main.json"
j = json.load(open(jpath))
j["margin0_split"] = out
json.dump(j, open(jpath, "w"), indent=1)
print("updated", jpath)
