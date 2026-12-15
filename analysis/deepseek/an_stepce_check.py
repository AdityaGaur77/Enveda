"""Exact alignment check for an_stepce: for molecules where (prec, adduct, n_raw) was ambiguous,
recompute feat.peaks per spectrum (deterministic, same function dump_fp used) and verify each
dumped row's n/prec/adduct against exactly one spectrum. Also verify S0 sc vs shipped scores,
and count strict len==1 (single-CE) vs len==0 (unknown-CE) rows among non-stepped rows.
Writes an_stepce_align.json with the exact stepped mask per (mid, row) for ambiguous mids.
"""
import importlib.util, json, os, pickle, sys, types
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"; D = f"{ROOT}/work/r1bench"
B = f"{ROOT}/ext/sanpier__casmi-spectrum-model-v1"

pk_mod = types.ModuleType("_r1_neural"); pk_mod.__path__ = [B]; sys.modules["_r1_neural"] = pk_mod
sp = importlib.util.spec_from_file_location("_r1_neural.features", os.path.join(B, "features.py"))
feat = importlib.util.module_from_spec(sp); sys.modules[sp.name] = feat; sp.loader.exec_module(feat)
cfg = json.load(open(os.path.join(B, "config.json")))

bench = {m["mid"]: m for m in json.load(open(f"{D}/bench_npc.json"))}
dump = pickle.load(open(f"{ROOT}/analysis/deepseek/ideas3/glm/dump_npc.pkl", "rb"))
ref = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))

# ---- 1) which molecules were ambiguous under (prec, adduct, n_raw)?
def ambiguous(bm, m):
    sps = bm["spectra"]; j = 0; amb = False
    for r in m["rows"]:
        hits = [k for k in range(j, len(sps))
                if float(sps[k]["prec"]) == r["prec"] and sps[k].get("adduct") == r["adduct"]
                and len(sps[k].get("mz") or []) == r["n_raw"]]
        if len(hits) > 1: amb = True
        if not hits: return False
        j = hits[0] + 1
    return amb

amb_mids = [mid for mid, m in dump["mols"].items() if mid in bench and ambiguous(bench[mid], m)]
print("ambiguous molecules:", len(amb_mids))

# ---- 2) exact re-alignment: recompute (n_processed) per spectrum, match rows in order
exact, mismatch = {}, 0
for mid in amb_mids:
    bm, m = bench[mid], dump["mols"][mid]
    proc = []
    for s in bm["spectra"]:
        try:
            p, n = feat.peaks(s["mz"], s["it"], s["prec"], cfg["max_peaks"])
            proc.append(None if n < cfg["min_peaks"] else n)
        except Exception:
            proc.append(None)
    j = 0; steps = []; ok = True
    for ri, r in enumerate(m["rows"]):
        hits = [k for k in range(j, len(bm["spectra"]))
                if proc[k] is not None and proc[k] == r["n"]
                and float(bm["spectra"][k]["prec"]) == r["prec"]
                and bm["spectra"][k].get("adduct") == r["adduct"]]
        if len(hits) != 1:
            ok = False; mismatch += 1; break
        j = hits[0] + 1
        steps.append(int(len(bm["spectra"][hits[0]].get("ce_ev") or []) > 1))
    if ok:
        exact[mid] = steps
print("exact re-alignment ok:", len(exact), "molecules; failures:", mismatch)

# how many molecules change their stepped labels / has_step status under exact alignment?
changed_lbl = changed_status = 0
for mid, steps in exact.items():
    m = dump["mols"][mid]; bm = bench[mid]
    j = 0; old = []
    for r in m["rows"]:
        hits = [k for k in range(j, len(bm["spectra"]))
                if float(bm["spectra"][k]["prec"]) == r["prec"] and bm["spectra"][k].get("adduct") == r["adduct"]
                and len(bm["spectra"][k].get("mz") or []) == r["n_raw"]]
        j = hits[0] + 1
        old.append(int(len(bm["spectra"][hits[0]].get("ce_ev") or []) > 1))
    if old != steps:
        changed_lbl += 1
        if any(old) != any(steps): changed_status += 1
print("molecules whose stepped labels change under exact alignment:", changed_lbl,
      "| whose has_step status flips:", changed_status)
json.dump(exact, open(f"{ROOT}/analysis/deepseek/an_stepce_align.json", "w"))

# ---- 3) S0 sc vs shipped scores
T, FPW = dump["temperature"], dump["fpw"]
maxd = 0.0
for mid, m in dump["mols"].items():
    if mid not in ref: continue
    s = ref[mid]
    k = [c for c in m["smiles"] if False]  # placeholder; keys are in m? keys not stored; use smiles->key via bench
    bm = bench.get(mid)
    if bm is None: continue
    key_by_sm = {}
    for c in bm["cands"]:
        key_by_sm.setdefault(c["smiles"], c["key"])
    idx = [i for i, sm in enumerate(m["smiles"]) if sm in key_by_sm and key_by_sm[sm] in s]
    if len(idx) < 2: continue
    old = np.array([s[key_by_sm[m["smiles"][i]]][2] for i in idx])
    new = (m["cos_raw"].mean(0) / T + FPW * m["fp_raw"].mean(0))[idx]
    maxd = max(maxd, float(np.abs(old - new).max()))
print("S0 (mean over dumped rows) vs shipped sc: max |diff| = %.2e" % maxd)

# ---- 4) strict single-CE (len==1) vs unknown-CE (len==0) composition of non-stepped rows
n_strict = n_zero = 0
both_strict = both_zeroonly = 0
for mid, m in dump["mols"].items():
    bm = bench.get(mid)
    if bm is None: continue
    j = 0; lens = []
    for r in m["rows"]:
        hits = [k for k in range(j, len(bm["spectra"]))
                if float(bm["spectra"][k]["prec"]) == r["prec"] and bm["spectra"][k].get("adduct") == r["adduct"]
                and len(bm["spectra"][k].get("mz") or []) == r["n_raw"]]
        j = hits[0] + 1
        lens.append(len(bm["spectra"][hits[0]].get("ce_ev") or []))
    if any(l > 1 for l in lens):
        n_strict += sum(1 for l in lens if l == 1); n_zero += sum(1 for l in lens if l == 0)
        if any(l == 1 for l in lens): both_strict += 1
        else: both_zeroonly += 1
print(f"among stepped molecules: non-stepped rows len==1: {n_strict}, len==0: {n_zero}; "
      f"molecules with a strict len==1 row: {both_strict}; stepped with only len==0 besides: {both_zeroonly}")
