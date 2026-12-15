import json, re, sys, base64, lzma
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb", encoding="utf-8"))
s = "".join(nb["cells"][9]["source"])
m = re.search(r"_v66ag_b85decode\('([^']+)'\)", s)
body = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", "replace")
out = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell7.py"
open(out, "w", encoding="utf-8").write(body)
print("decoded", len(body), "->", out)
kws = ["collision_energy", "ionization_mode", "instrument", "adduct", "ms2_normalized", "groupby",
       "test.parquet", "M+Na", "CH2O2", "HCOO", "merged", "spectrum_id", "base_peak"]
for k in kws:
    print(f"{k}: {body.count(k)} hits")
