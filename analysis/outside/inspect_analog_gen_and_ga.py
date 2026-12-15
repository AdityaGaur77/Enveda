import json, re, base64, lzma

# Check all files in p524 cell 32
nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
s32 = "".join(nb["cells"][32]["source"])
pairs = re.findall(r"'([^']+)':\s*\('([0-9a-f]+)',\s*'([^']+)'\)", s32)
for name, sha, payload in pairs:
    data = lzma.decompress(base64.b85decode(payload)).decode("utf-8", errors="replace")
    print(f"=== cell32: {name} ({len(data)}c) ===")
    if name == "analog_gen.py":
        print(data)
    elif name == "analog_ranker3.txt":
        print("\n".join(data.splitlines()[:35]))

# Check diffs between p524, p524ga, p524sp
nb_ga = json.load(open("kaggle/p524ga/casmi26-p524ga.ipynb", encoding="utf-8"))
nb_sp = json.load(open("kaggle/p524sp/casmi26-p524sp.ipynb", encoding="utf-8"))
print("\n=== p524ga config cell 3 ===")
print("".join(nb_ga["cells"][3]["source"])[:1500])
print("\n=== p524ga diff vs p524 ===")
# Print any code cell in p524ga that differs from p524's corresponding cell
p524_srcs = {"".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
for i, c in enumerate(nb_ga["cells"]):
    if c["cell_type"] != "code": continue
    s = "".join(c["source"])
    if s not in p524_srcs:
        head = [l for l in s.splitlines() if l.strip()][0][:90]
        print(f"  p524ga cell {i} differs ({len(s)}c): {head}")
        if len(s) < 3000:
            print(s[:1500])
