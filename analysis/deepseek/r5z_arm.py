"""Lens Z final arm: metadata-routed neural overrule with abstention, bench_npc.

Base B = z(nn_best sc) + z(gl_ftA) + z(pop)  (GL missing -> molecule min; the project's
shipped bench blend, HANDOFF 0.663 on GL-covered).
Arm    = B + lam * z(S(m)) * 1[S(m) routed]; S(m) chosen per metadata cell on the FIT half.
Random-jitter control: B + lam * z(gaussian noise), same lam grid, fit-selected, 200 draws.

Fit half chooses (cell -> scorer map) by mean dMRR at REF_LAM; a cell abstains when its best
gain <= 0. lam is then chosen on fit over the grid. Test half is reported once per rule.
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
_LOG = open(f"{R}/analysis/deepseek/work/r5z_arm.txt", "w", encoding="utf-8")
sys.stdout = _Tee(sys.__stdout__, _LOG)
D = f"{R}/work/r1bench"
LAMS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
REF_LAM = 0.30
N_JIT = 200


def load(n):
    return json.load(open(f"{D}/{n}"))


bench = json.load(open(f"{D}/bench_npc.json"))
gl_ft = load("scores_glacier_ftA_bench_npc.json")
nn_best = load("scores_neural_best_validation_model_npc.json")
nn_ctrl = load("scores_neural_control_npc.json")
nn_synth = load("scores_neural_synth_npc.json")
sb = {t: load(f"scores_neural_specbridge_{t}_npc.json") for t in
      ["msgym_aromatic", "msgym_kekule", "msnlib", "sverse"]}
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


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def boot(d, seed=0, nboot=4000):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(nboot, len(d)))
    bs = d[idx].mean(axis=1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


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
    ad = "[M+H]+" if ads == ["[M+H]+"] else "[M-H]-" if ads == ["[M-H]-"] else \
         "[M+NH4]+" if ads == ["[M+NH4]+"] else "mixed/other"
    glv = np.array([gl_ft.get(m["mid"], {}).get(c["smiles"], np.nan) for c in cs])
    hasgl = int(np.isfinite(glv).any())
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)])) if hasgl else np.zeros(len(cs))
    base = z([(nn_best.get(m["mid"], {}).get(c["key"]) or [np.nan] * 3)[2] for c in cs]) + z(glf) + z([c["pop"] for c in cs])
    sv = {name: z([(d.get(m["mid"], {}).get(c["key"]) or [np.nan] * 3)[idx] for c in cs]) for name, (d, idx) in SRC.items()}
    mols.append(dict(mid=m["mid"], h=half(m["mid"]), ti=ti, mass=m["mass"], pol=pol, ad=ad,
                     n_spec=len(spec), hasgl=hasgl, base=base, sv=sv))
massmed = np.median([m["mass"] for m in mols])

CELLS = {
    "adduct": lambda m: m["ad"],
    "mass2": lambda m: "hi" if m["mass"] >= massmed else "lo",
    "mode": lambda m: m["pol"],
    "nspec1": lambda m: "n1" if m["n_spec"] == 1 else "n2-4",
    "adduct_x_mass": lambda m: (m["ad"], "hi" if m["mass"] >= massmed else "lo"),
    "mode_x_mass": lambda m: (m["pol"], "hi" if m["mass"] >= massmed else "lo"),
    "mode_x_adduct": lambda m: (m["pol"], m["ad"]),
    "adduct_x_nspec": lambda m: (m["ad"], "n1" if m["n_spec"] == 1 else "n2-4"),
}


def run(pop_name, sub):
    fit = [m for m in sub if m["h"] == "fit"]
    test = [m for m in sub if m["h"] == "test"]
    bf = np.array([mrr(m["base"], m["ti"]) for m in fit])
    bt = np.array([mrr(m["base"], m["ti"]) for m in test])
    print(f"\n########## {pop_name}: n={len(sub)} fit {len(fit)} test {len(test)}  base fit {bf.mean():.4f} test {bt.mean():.4f}")

    def vals(ms, s_of, lam):
        return np.array([mrr(m["base"] + lam * (m["sv"][s_of(m)] if s_of(m) else 0.0), m["ti"]) for m in ms])

    gain_ref = {s: (vals(fit, lambda m, s=s: s, REF_LAM) - bf).mean() for s in SC}
    gbest = max(SC, key=lambda s: gain_ref[s])
    print(f"  fit ref-lam gain by scorer: " + " ".join(f"{s}:{gain_ref[s]:+.3f}" for s in SC) + f"  -> {gbest}")

    def report(s_of, label):
        lf = {lam: (vals(fit, s_of, lam) - bf).mean() for lam in LAMS}
        lam = max(LAMS, key=lambda l: (lf[l], -l))
        dt = vals(test, s_of, lam) - bt
        mean, lo, hi = boot(dt)
        w = int(np.sum(dt > 1e-12)); l = int(np.sum(dt < -1e-12))
        print(f"  {label:24s} lam {lam:.2f} fit {lf[lam]:+.4f} | test {mean:+.4f} [{lo:+.4f},{hi:+.4f}] W/L {w}/{l}")
        return dict(lam=lam, fit=lf[lam], test=mean, lo=lo, hi=hi, W=w, L=l)

    fixed = report(lambda m: gbest, f"fixed [{gbest}]")
    res = {}
    for cname, fn in CELLS.items():
        cmap = {}
        for cell in sorted(set(fn(m) for m in fit), key=str):
            subc = [m for m in fit if fn(m) == cell]
            if len(subc) < 25:
                cmap[cell] = gbest
                continue
            b = np.array([mrr(m["base"], m["ti"]) for m in subc])
            g = {s: (vals(subc, lambda m, s=s: s, REF_LAM) - b).mean() for s in SC}
            best = max(SC, key=lambda s: g[s])
            cmap[cell] = best if g[best] > 0 else None
        res[cname] = report(lambda m, fn=fn, cmap=cmap: cmap.get(fn(m), gbest), f"meta:{cname}")
        shown = {str(k): (v if v else "ABSTAIN") for k, v in cmap.items()}
        print(f"      map {shown}")

    rng = np.random.default_rng(0)
    jt = []
    for dr in range(N_JIT):
        noise = {m["mid"]: z(rng.standard_normal(len(m["base"]))) for m in sub}
        av = lambda ms, lam: np.array([mrr(m["base"] + lam * noise[m["mid"]], m["ti"]) for m in ms])
        lf = {lam: (av(fit, lam) - bf).mean() for lam in LAMS}
        lam = max(LAMS, key=lambda l: (lf[l], -l))
        jt.append((av(test, lam) - bt).mean())
    jt = np.array(jt)
    print(f"  jitter {N_JIT} draws: mean {jt.mean():+.4f} p50 {np.percentile(jt,50):+.4f} p95 {np.percentile(jt,95):+.4f} max {jt.max():+.4f}")
    for cname, r in [("fixed", fixed)] + list(res.items()):
        frac = np.mean(jt >= r["test"])
        print(f"  >> {cname:14s} test {r['test']:+.4f}  jitter>=arm {frac:.1%}  {'BEATS' if frac < 0.05 else 'does not beat'}")


run("GL-blind (swap analog)", [m for m in mols if not m["hasgl"]])
run("all bench_npc", mols)
