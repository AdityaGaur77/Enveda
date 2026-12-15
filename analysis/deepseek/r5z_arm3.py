"""Lens Z final v4: the rank-1-only version of the arm.

Arm: add a margin bonus lam to the top candidate of a metadata-chosen scorer S(m)
(abstain per cell when the fit-half rank-1 record is not positive). Fit selects lam by
rank-1 net (W-L) over the grid. Controls, same grid, same criterion, 200 draws:
  onehot : bonus to a RANDOM candidate
  gauss  : gaussian score jitter z
Reports test net W-L, precision and MRR d as secondary.
"""
import hashlib
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class _Tee:
    def __init__(self, *fs):
        self.fs = fs

    def write(self, s):
        for f in self.fs:
            f.write(s)
            f.flush()

    def flush(self):
        for f in self.fs:
            f.flush()


R = r"C:/Users/adity/Downloads/Enveda"
_LOG = open(f"{R}/analysis/deepseek/work/r5z_arm3.txt", "w", encoding="utf-8")
sys.stdout = _Tee(sys.__stdout__, _LOG)
D = f"{R}/work/r1bench"
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
N_CTRL = 200


def load(n):
    return json.load(open(f"{D}/{n}"))


bench = json.load(open(f"{D}/bench_npc.json"))
gl_ft = load("scores_glacier_ftA_bench_npc.json")
nn_best = load("scores_neural_best_validation_model_npc.json")
nn_ctrl = load("scores_neural_control_npc.json")
nn_synth = load("scores_neural_synth_npc.json")
sb = {t: load(f"scores_neural_specbridge_{t}_npc.json") for t in ["msgym_aromatic", "msgym_kekule", "msnlib", "sverse"]}
SRC = {"nn_best": (nn_best, 2), "nn_ctrl": (nn_ctrl, 2), "nn_synth": (nn_synth, 2),
       "sb_msgym_arom": (sb["msgym_aromatic"], 0), "sb_msgym_kek": (sb["msgym_kekule"], 0),
       "sb_msnlib": (sb["msnlib"], 0), "sb_sverse": (sb["sverse"], 0)}
SC = list(SRC)


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    out = np.zeros_like(v)
    out[ok] = (v[ok] - v[ok].mean()) / (v[ok].std() + 1e-9)
    return out


def ta_rank(s):
    s = np.asarray(s, float)
    n = len(s)
    order = np.argsort(-s, kind="mergesort")
    r = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def mrr(s, ti):
    s = np.asarray(s, float)
    if not np.isfinite(s).any() or not np.isfinite(s[ti]):
        return 0.0
    s = np.where(np.isfinite(s), s, np.nanmin(s[np.isfinite(s)]) - 1.0)
    r = ta_rank(s)[ti]
    return 0.0 if r > 25 else 1.0 / r


def r1(s, ti):
    s = np.asarray(s, float)
    return int(ta_rank(s)[ti] == 1)


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


mols = []
for m in bench:
    cs = m["cands"]
    y = np.array([int(c["truth"]) for c in cs])
    if y.sum() != 1:
        continue
    ti = int(np.where(y == 1)[0][0])
    spec = m["spectra"]
    modes = set(s.get("mode") for s in spec)
    pol = "both" if len(modes) > 1 else ("pos" if "positive" in modes else "neg")
    ads = sorted(set(a for s in spec for a in ([s.get("adduct")] if isinstance(s.get("adduct"), str) else (s.get("adduct") or []))))
    ad = "[M+H]+" if ads == ["[M+H]+"] else "[M-H]-" if ads == ["[M-H]-"] else "[M+NH4]+" if ads == ["[M+NH4]+"] else "mixed/other"
    glv = np.array([gl_ft.get(m["mid"], {}).get(c["smiles"], np.nan) for c in cs])
    hasgl = int(np.isfinite(glv).any())
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)])) if hasgl else np.zeros(len(cs))
    base = z([(nn_best.get(m["mid"], {}).get(c["key"]) or [np.nan] * 3)[2] for c in cs]) + z(glf) + z([c["pop"] for c in cs])
    sv = {name: z([(d.get(m["mid"], {}).get(c["key"]) or [np.nan] * 3)[idx] for c in cs]) for name, (d, idx) in SRC.items()}
    mols.append(dict(mid=m["mid"], h=half(m["mid"]), ti=ti, ad=ad, pol=pol, n_spec=len(spec), hasgl=hasgl,
                     base=base, top={s: int(np.argmax(sv[s])) for s in SC},
                     net={s: (int(np.argmax(sv[s]) == ti) - int(np.argmax(base) == ti)) for s in SC},
                     sv=sv))
massmed = np.median([m["mass"] for m in []] or [0])


def run(name, sub):
    fit = [m for m in sub if m["h"] == "fit"]
    test = [m for m in sub if m["h"] == "test"]
    print(f"\n########## {name}: n={len(sub)} fit {len(fit)} test {len(test)}")

    def vals(ms, idx_of, lam):
        out = []
        for m in ms:
            i = idx_of(m)
            s = m["base"] if i is None else m["base"] + lam * np.eye(len(m["base"]))[i]
            out.append((r1(s, m["ti"]), mrr(s, m["ti"])))
        return np.array(out)

    def choose(ms, idx_of):
        g = {l: (vals(ms, idx_of, l)[:, 0].sum() - np.sum([r1(m["base"], m["ti"]) for m in ms])) for l in LAMS}
        return max(LAMS, key=lambda l: (g[l], -l)), g

    def report(idx_of, label):
        lam, g = choose(fit, idx_of)
        r = vals(test, idx_of, lam)
        b = np.array([(r1(m["base"], m["ti"]), mrr(m["base"], m["ti"])) for m in test])
        net = int(r[:, 0].sum() - b[:, 0].sum())
        w = int(((r[:, 0] == 1) & (b[:, 0] != 1)).sum())
        l = int(((r[:, 0] != 1) & (b[:, 0] == 1)).sum())
        dm = float((r[:, 1] - b[:, 1]).mean())
        print(f"  {label:22s} lam {lam:.2f} fit net {int(g[lam]):+3d} | test net {net:+3d} (W {w}/L {l}) dMRR {dm:+.4f}")
        return net

    base_ctrl = []
    rng = np.random.default_rng(0)
    for dr in range(N_CTRL):
        ridx = {m["mid"]: int(rng.integers(0, len(m["base"]))) for m in sub}
        base_ctrl.append(report(lambda m, ridx=ridx: ridx[m["mid"]], f"_ctrl_onehot#{dr}") if False else None)
    # faster: compute control distribution without printing
    ctrl = []
    for dr in range(N_CTRL):
        ridx = {m["mid"]: int(rng.integers(0, len(m["base"]))) for m in sub}
        lam, _ = choose(fit, lambda m, ridx=ridx: ridx[m["mid"]])
        r = vals(test, lambda m, ridx=ridx: ridx[m["mid"]], lam)
        b = np.array([r1(m["base"], m["ti"]) for m in test])
        ctrl.append(int(r[:, 0].sum() - b.sum()))
    ctrl = np.array(ctrl)
    print(f"  onehot ctrl net: mean {ctrl.mean():+.2f} p95 {np.percentile(ctrl,95):+.1f} max {ctrl.max():+.0f}")
    out = {}
    out["fixed_ctrl"] = report(lambda m: m["top"]["nn_ctrl"], "fixed [nn_ctrl]")
    out["ammonium"] = report(lambda m: m["top"]["nn_ctrl"] if m["ad"] == "[M+NH4]+" else None, "NH4->nn_ctrl else abstain")
    for cname, fn in [("adduct", lambda m: m["ad"]), ("mode", lambda m: m["pol"])]:
        cmap = {}
        for cell in sorted(set(fn(m) for m in fit), key=str):
            subc = [m for m in fit if fn(m) == cell]
            if len(subc) < 25:
                cmap[cell] = "nn_ctrl"
                continue
            g = {s: sum(m["net"][s] for m in subc) for s in SC}
            best = max(SC, key=lambda s: g[s])
            cmap[cell] = best if g[best] > 0 else None
        out[cname] = report(lambda m, fn=fn, cmap=cmap: (m["top"][cmap[fn(m)]] if cmap.get(fn(m)) else None), f"meta:{cname}")
        print(f"      map { {str(k): (v or 'ABSTAIN') for k, v in cmap.items()} }")
    for k, v in out.items():
        print(f"  >> {k:12s} net {v:+3d}  ctrl>=arm {np.mean(ctrl >= v):.1%}")
    return out


res = {}
res["blind"] = run("GL-blind (swap analog)", [m for m in mols if not m["hasgl"]])
res["all"] = run("all bench_npc", mols)
json.dump(res, open(f"{R}/analysis/deepseek/work/r5z_arm3.json", "w"), indent=1, default=float)
print("\nsaved")
