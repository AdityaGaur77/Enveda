"""Debug exact alignment on the first ambiguous molecule."""
import importlib.util, json, os, pickle, sys, types
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"; D = f"{ROOT}/work/r1bench"
B = f"{ROOT}/ext/sanpier__casmi-spectrum-model-v1"

pk_mod = types.ModuleType("_r1_neural"); pk_mod.__path__ = [B]; sys.modules["_r1_neural"] = pk_mod
sp = importlib.util.spec_from_file_location("_r1_neural.features", os.path.join(B, "features.py"))
feat = importlib.util.module_from_spec(sp); sys.modules[sp.name] = feat; sp.loader.exec_module(feat)
cfg = json.load(open(os.path.join(B, "config.json")))
print("min_peaks", cfg.get("min_peaks"), "max_peaks", cfg.get("max_peaks"))

bench = {m["mid"]: m for m in json.load(open(f"{D}/bench_npc.json"))}
dump = pickle.load(open(f"{ROOT}/analysis/deepseek/ideas3/glm/dump_npc.pkl", "rb"))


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
mid = amb_mids[0]
bm, m = bench[mid], dump["mols"][mid]
print("mid", mid, "spectra", len(bm["spectra"]), "rows", len(m["rows"]))
for k, s in enumerate(bm["spectra"]):
    try:
        p, n = feat.peaks(s["mz"], s["it"], s["prec"], cfg["max_peaks"])
        info = f"n={int(n)}"
    except Exception as e:
        n = None; info = f"EXC {type(e).__name__}: {e}"
    print(f"  sp[{k}] prec={s['prec']} adduct={s.get('adduct')} n_raw={len(s.get('mz') or [])} "
          f"ce={s.get('ce_ev')} -> {info}")
print("rows:", [(r["n"], r["n_raw"], r["prec"], r["adduct"]) for r in m["rows"]])
