"""Lens Z final: metadata-routed model choice on bench_npc, with two controls.

Base B = z(nn_best sc) + z(gl_ftA) + z(pop)   (the project's shipped bench blend; GL missing -> min).
Arm     = B + lam * z(S(m)), S chosen per metadata cell on the FIT half (abstain if cell gain <= 0).
Controls, same lam grid, fit-selected, 200 draws each:
  jitter  : B + lam * z(gaussian noise)                    (the required control)
  shuffle : B + lam * z(S(m) of a random OTHER molecule)   (same scorer, same routing, wrong pairing)

Metrics on the test half: dMRR@25 (tie-averaged), paired bootstrap CI, improved/worsened molecules,
rank-1 gained/lost.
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
_LOG = open(f"{R}/analysis/deepseek/work/r5z_arm2.txt", "w", encoding="utf-8")
sys.stdout = _Tee(sys.__stdout__, _LOG)
D = f"{R}/work/r1bench"
LAMS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 1.00]
REF_LAM = 0.30
N_CTRL = 200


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


def t_rank(s, ti):
    s = np.asarray(s, float)
    if not np.isfinite(s).any() or not np.isfinite(s[ti]):
        return np.inf
    s = np.where(np.isfinite(s), s, np.nanmin(s[np.isfinite(s)]) - 1.0)
    return ta_rank(s)[ti]


def mrr(s, ti):
    r = t_rank(s, ti)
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
    "adduct": (lambda m: m["ad"], "gain"),
    "mode": (lambda m: m["pol"], "gain"),
    "adduct_x_nspec": (lambda m: (m["ad"], "n1" if m["n_spec"] == 1 else "n2-4"), "gain"),
    "mode_x_mass": (lambda m: (m["pol"], "hi" if m["mass"] >= massmed else "lo"), "gain"),
    "net_adduct": (lambda m: m["ad"], "net"),
    "net_mode": (lambda m: m["pol"], "net"),
}


def run(pop_name, sub):
    fit = [m for m in sub if m["h"] == "fit"]
    test = [m for m in sub if m["h"] == "test"]
    bf = np.array([mrr(m["base"], m["ti"]) for m in fit])
    bt = np.array([mrr(m["base"], m["ti"]) for m in test])
    rf = np.array([t_rank(m["base"], m["ti"]) for m in fit])
    print(f"\n########## {pop_name}: n={len(sub)} fit {len(fit)} test {len(test)}  base fit {bf.mean():.4f} test {bt.mean():.4f}")

    def apply(ms, vec_of, lam):
        return [m["base"] + lam * vec_of(m) for m in ms]

    def ev(ms, vec_of, lam):
        sc = apply(ms, vec_of, lam)
        return np.array([mrr(s, m["ti"]) for s, m in zip(sc, ms)])

    def choose_lam(vec_of):
        g = {l: (ev(fit, vec_of, l) - bf).mean() for l in LAMS}
        return max(LAMS, key=lambda l: (g[l], -l)), g

    gain_ref = {s: (ev(fit, lambda m, s=s: m["sv"][s], REF_LAM) - bf).mean() for s in SC}
    gbest = max(SC, key=lambda s: gain_ref[s])
    print("  fit ref-lam gain: " + " ".join(f"{s}:{gain_ref[s]:+.3f}" for s in SC) + f" -> {gbest}")

    def summarize(vec_of, label, ctrl=None):
        lam, g = choose_lam(vec_of)
        st = apply(test, vec_of, lam)
        st_m = np.array([mrr(s, m["ti"]) for s, m in zip(st, test)])
        st_r = np.array([t_rank(s, m["ti"]) for s, m in zip(st, test)])
        dt = st_m - bt
        mean, lo, hi = boot(dt)
        imp = int(np.sum(dt > 1e-12)); wor = int(np.sum(dt < -1e-12))
        r1g = int(np.sum((st_r == 1) & (np.array([t_rank(m["base"], m["ti"]) for m in test]) > 1)))
        r1l = int(np.sum((st_r > 1) & (np.array([t_rank(m["base"], m["ti"]) for m in test]) == 1)))
        line = f"  {label:22s} lam {lam:.2f} fit {g[lam]:+.4f} | test {mean:+.4f} [{lo:+.4f},{hi:+.4f}] imp/wor {imp}/{wor} r1 {r1g}g/{r1l}l"
        if ctrl is not None:
            line += f" | ctrl>=arm jitter {np.mean(ctrl['jitter'] >= mean):.1%}"
            sh = np.asarray(ctrl.get("shuffle", []), float)
            if len(sh) and np.isfinite(sh).all():
                line += f" shuffle {np.mean(sh >= mean):.1%}"
        print(line)
        return dict(label=label, lam=lam, fit=g[lam], test=mean, lo=lo, hi=hi, imp=imp, wor=wor, r1g=r1g, r1l=r1l)

    # controls: random draws, each with its own fit-selected lam
    rng = np.random.default_rng(0)
    jit = []
    for dr in range(N_CTRL):
        noise = {m["mid"]: z(rng.standard_normal(len(m["base"]))) for m in sub}
        lam, _ = choose_lam(lambda m, noise=noise: noise[m["mid"]])
        jit.append((ev(test, lambda m, noise=noise: noise[m["mid"]], lam) - bt).mean())
    ctrl_j = np.array(jit)
    print(f"  jitter  mean {ctrl_j.mean():+.4f} p95 {np.percentile(ctrl_j,95):+.4f} max {ctrl_j.max():+.4f}")
    # shuffle control is rule-specific: recompute inside each rule below
    out = {}
    out["fixed"] = summarize(lambda m: m["sv"][gbest], f"fixed [{gbest}]", {"jitter": ctrl_j, "shuffle": np.array([np.nan])})
    for cname, (fn, crit) in CELLS.items():
        cmap = {}
        for cell in sorted(set(fn(m) for m in fit), key=str):
            subc = [m for m in fit if fn(m) == cell]
            if len(subc) < 25:
                cmap[cell] = gbest
                continue
            b = np.array([mrr(m["base"], m["ti"]) for m in subc])
            if crit == "gain":
                g = {s: (ev(subc, lambda m, s=s: m["sv"][s], REF_LAM) - b).mean() for s in SC}
            else:  # rank-1 overrule net W-L of each scorer vs the base leader
                g = {}
                for s in SC:
                    tot = 0
                    for m in subc:
                        lead = int(np.argmax(m["base"]))
                        top = int(np.argmax(m["sv"][s]))
                        if top != lead:
                            tot += int(top == m["ti"]) - int(lead == m["ti"])
                    g[s] = tot
            best = max(SC, key=lambda s: g[s])
            cmap[cell] = best if g[best] > 0 else None
        vec = lambda m, fn=fn, cmap=cmap: (m["sv"][cmap[fn(m)]] if cmap.get(fn(m)) else np.zeros(len(m["base"])))
        # rule-specific shuffle: chosen scorer's vector from another molecule
        rng2 = np.random.default_rng(1)
        by_len = {}
        for m in sub:
            by_len.setdefault(len(m["base"]), []).append(m)
        sh = []
        for dr in range(N_CTRL):
            perm = {m["mid"]: by_len[len(m["base"])][int(rng2.integers(0, len(by_len[len(m["base"])])))]
                    for m in sub}
            perm_vec = lambda m, perm=perm, fn=fn, cmap=cmap: (
                perm[m["mid"]]["sv"][cmap[fn(m)]] if cmap.get(fn(m)) else np.zeros(len(m["base"])))
            lam, _ = choose_lam(perm_vec)
            sh.append((ev(test, perm_vec, lam) - bt).mean())
        sh = np.array(sh)
        out[cname] = summarize(vec, f"meta:{cname}", {"jitter": ctrl_j, "shuffle": sh})
        print(f"      map { {str(k): (v or 'ABSTAIN') for k, v in cmap.items()} }")
        print(f"      shuffle ctrl mean {sh.mean():+.4f} p95 {np.percentile(sh,95):+.4f} max {sh.max():+.4f}")
    return out


res = {}
res["blind"] = run("GL-blind (swap analog)", [m for m in mols if not m["hasgl"]])
res["all"] = run("all bench_npc", mols)
json.dump(res, open(f"{R}/analysis/deepseek/work/r5z_arm2.json", "w"), indent=1, default=float)
print("\nsaved work/r5z_arm2.json")
