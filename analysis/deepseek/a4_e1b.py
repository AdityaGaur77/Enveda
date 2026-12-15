import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_frozen_0465.ipynb", encoding="utf-8"))
src = "".join(nb["cells"][32]["source"])
for pat in [r"merge_peaks\(", r"specs\s*=", r"def channels|def per_molecule|def molecule_channels",
            r"for .* in .*groupby|mol_id|molecule_id"]:
    print("=========", pat)
    for m in list(re.finditer(pat, src))[:8]:
        a = max(0, m.start() - 150)
        b = min(len(src), m.end() + 300)
        print("…", src[a:b].replace("\n", " ⏎ ")[:430], "…")
