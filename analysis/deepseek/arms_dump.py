import json, sys, io, os

NB = r"ref_notebooks/p514/casmi26-0-514-what-moved-the-board-78-arms/casmi26-0-514-what-moved-the-board-78-arms.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
cells = nb["cells"]
print("total cells", len(cells))
code_i = 0
out = io.StringIO()
for i, c in enumerate(cells):
    src = "".join(c.get("source", []))
    kind = c["cell_type"]
    idx = f"c{i}"
    if kind == "code":
        idx += f"/code{code_i}"
        code_i += 1
    print(idx, kind, len(src))
    out.write(f"\n===== {idx} {kind} src {len(src)} chars =====\n")
    out.write(src)
    if kind == "code":
        outs = c.get("outputs", [])
        for j, o in enumerate(outs):
            out.write(f"\n----- {idx} output {j} type={o.get('output_type')} -----\n")
            if "text" in o:
                out.write("".join(o["text"]))
            data = o.get("data", {})
            for k, v in data.items():
                if k == "image/png":
                    out.write(f"[image/png {len(v)} b64 chars]\n")
                else:
                    out.write(f"[{k}]\n" + "".join(v) + "\n")
open("analysis/deepseek/work/arms_78_full.txt", "w", encoding="utf-8").write(out.getvalue())
print("wrote work/arms_78_full.txt", len(out.getvalue()))
