import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_frozen_0465.ipynb", encoding="utf-8"))
src = "".join(nb["cells"][32]["source"])
# find query-side spectrum selection: how many spectra per molecule enter the channels
for pat in [r"def load_test|def load_queries|test\.parquet|read_parquet\(sys\.argv|def main\(",
            r"for .*row|groupby\('molecule_id'\)|groupby\(\"molecule_id\"\)",
            r"n_ce|collision|merged|ce_n|ce_mean"]:
    print("=========", pat)
    for m in list(re.finditer(pat, src))[:6]:
        a = max(0, m.start() - 120)
        b = min(len(src), m.end() + 260)
        print("…", src[a:b].replace("\n", " ⏎ ")[:360], "…")
