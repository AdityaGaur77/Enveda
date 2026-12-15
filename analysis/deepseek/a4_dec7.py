import json, re, sys, base64, lzma
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb", encoding="utf-8"))
s = "".join(nb["cells"][7]["source"])
i = s.find(".b85decode('")
j = s.find("')", i)
blob = s[i + 12 : j]
body = lzma.decompress(base64.b85decode(blob)).decode("utf-8", "replace")
out = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell5.py"
open(out, "w", encoding="utf-8").write(body)
print("decoded", len(body))
for k in ["collision_energy", "ionization_mode", "instrument", "adduct", "ms2_normalized", "ms2_mzs",
          "test.parquet", "M+Na", "CH2O2", "spectrum", "merged", "precursor"]:
    print(f"{k}: {body.count(k)}")
