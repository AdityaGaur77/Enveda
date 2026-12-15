# AN_LBMAP — final numbers for the report
import os, json, math
import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"
W = os.path.join(ROOT, "analysis", "deepseek", "work")

meta = json.load(open(os.path.join(W, "lbmap_meta.json")))
mids = sorted(meta)

# ---- weak group on the full 400 (kout_rrk evidence parquet) ----
ev = pd.read_parquet(os.path.join(ROOT, "branch_p540", "kout_rrk", "frozen_candidate_evidence.parquet"))
libmax = ev.groupby("molecule_id")["library_max"].max()
n_weak = sum(1 for m in mids if libmax.get(m, 1.0) < 0.825 and meta[m]["pos_only"])
n_libcov = sum(1 for m in mids if m in libmax.index)
q = libmax.quantile([0.25, 0.5, 0.75]).round(3).to_dict()
print(f"weak (lib<0.825 & pos-only): {n_weak}/400; lib coverage {n_libcov}/400; lib quartiles {q}")

# ---- the 12 smoke mids: composition ----
smoke12 = ["m_005e53","m_006153","m_00b5aa","m_01e922","m_0259d4","m_02d188",
           "m_0318b5","m_043e86","m_050bf1","m_05b52e","m_068354","m_06e13d"]
print("\nsmoke-12 composition:")
for m in smoke12:
    mm = meta[m]
    print(f"  {m} weak={mm['weak']} pos_only={mm['pos_only']} lib={mm['lib_max']:.3f} mz={mm['mz_max']:.1f} adducts={mm['adducts']}")

# ---- pairs among the real-family lists, restricted to smoke-12 (the only real rows) ----
def load(rel):
    df = pd.read_csv(os.path.join(ROOT, rel))
    df.columns = ["molecule_id", "smiles"]
    return df.set_index("molecule_id")["smiles"].astype(str).to_dict()

fam = {
    "baseline0465": load(r"kaggle\nn480-ctrl\out\submission_baseline0465.csv"),
    "public0466":   load(r"kaggle\nn480-ctrl\out\submission_public0466.csv"),
    "ctrl":         load(r"kaggle\nn480-ctrl\out\submission.csv"),
    "v2np":         load(r"work\klogs\casmi26-nn480-v2np\submission.csv"),
    "reference":    load(r"kaggle\nn480-ctrl\out\submission_reference.csv"),
}
scores = {"baseline0465": 0.465, "public0466": 0.466, "ctrl": 0.474, "v2np": 0.481}

def top(s, k=25):
    return [c.strip() for c in s.split(";") if c.strip()][:k]

import itertools
print("\nwithin-family diffs on the 12 real rows (rank1 = list head changes):")
for a, b in itertools.combinations(fam, 2):
    r1 = sum(1 for m in smoke12 if top(fam[a][m], 1) != top(fam[b][m], 1))
    t5 = sum(1 for m in smoke12 if top(fam[a][m], 5) != top(fam[b][m], 5))
    t25 = sum(1 for m in smoke12 if set(top(fam[a][m])) != set(top(fam[b][m])))
    d = (scores.get(a), scores.get(b))
    dl = round(d[0]-d[1], 4) if all(x is not None for x in d) else None
    print(f"  {a:13s} vs {b:13s} dLB={dl}  r1={r1}/12 t5={t5}/12 t25set={t25}/12")

# 1-row probe pair
a, b = fam["baseline0465"][ "m_06e13d"], fam["reference"]["m_06e13d"]
print("\nprobe pair baseline0465 vs reference on m_06e13d: rank12<->17 swap;",
      "delta if public & truth among the two:", round(1/12-1/17, 4), "=> LB", round((1/12-1/17)/125, 5))

# ---- identifiability: mask noise on a hypothetical FULL scored pair ----
# diff density from the local p514-family full runs (real 400-row lists, local, unscored)
def difflist(p1, p2):
    d1, d2 = load(p1), load(p2)
    out = {}
    for m in mids:
        t1, t2 = top(d1[m]), top(d2[m])
        if t1 != t2:
            out[m] = (t1[0] != t2[0], len(set(t1) ^ set(t2)))
    return out

pairs_local = {
    "negmode on/off": (r"analysis\negmode\work\submission.csv", r"analysis\negmode\work\submission_pre_negmode.csv"),
    "vt on/off": (r"analysis\uniqpost\runs\commit\submission.csv", r"analysis\uniqpost\runs\commit\submission_before_vt.csv"),
    "uniqpost vs pre": (r"analysis\uniqpost\runs\planted\submission.csv", r"analysis\uniqpost\runs\planted\uniqpost\submission_pre_uniq.csv"),
}
print("\nlocal full-run knob pairs (diff-set size and group skew):")
for name, (p1, p2) in pairs_local.items():
    d = difflist(p1, p2)
    n = len(d)
    nweak = sum(1 for m in d if meta[m]["weak"])
    npos = sum(1 for m in d if meta[m]["pos_only"])
    nhasneg = n - npos
    r1 = sum(1 for v in d.values() if v[0])
    # mask noise: |D∩P| ~ Hypergeom(400,125,|D|); sd = sqrt(|D|*p*(1-p)*(400-|D|)/399), p=125/400
    p = 125/400
    sd = math.sqrt(n*p*(1-p)*(400-n)/399)
    print(f"  {name:18s} |D|={n:3d} r1={r1:3d} weak={nweak:3d} has-neg={nhasneg:3d}  sd(|D∩P|)={sd:.1f} of {n*p:.1f} expected public")

# ---- score-side noise floor ----
print("\nnoise floor: public board granularity 0.001; third-party repeated-score sd ~0.016 (HANDOFF 11-27/28).")
print("one rank-2->1 flip on ~125 public = +0.004. gold gap 0.011 = ~3 flips.")
