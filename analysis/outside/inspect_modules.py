import json, re, base64, lzma

nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))

# 1. Remainder of analog_gen.py and frag_rescore.py from cell 32
s32 = "".join(nb["cells"][32]["source"])
pairs = dict((n, lzma.decompress(base64.b85decode(p)).decode("utf-8", errors="replace"))
             for n, _, p in re.findall(r"'([^']+)':\s*\('([0-9a-f]+)',\s*'([^']+)'\)", s32))
print("=== analog_gen.py lines 90..end ===")
print("\n".join(pairs["analog_gen.py"].splitlines()[85:]))

print("\n=== frag_rescore.py head ===")
print("\n".join(pairs["frag_rescore.py"].splitlines()[:100]))

# 2. Cell 7 MODULES: neural_scores.py, consensus.py, outsiders.py, ranking.py
s7 = "".join(nb["cells"][7]["source"])
c7 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", s7).group(1))).decode("utf-8", errors="replace")
ns = {}
exec_part = c7.split("FROZEN_B64")[0]
exec(exec_part, ns)
for k in ["neural_scores.py", "consensus.py", "outsiders.py", "ranking.py"]:
    print(f"\n=== MODULES[{k}] ({len(ns['MODULES'][k])}c) ===")
    print(ns["MODULES"][k][:2500])
