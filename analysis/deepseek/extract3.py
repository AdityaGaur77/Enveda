from pathlib import Path

src = Path(r"analysis/deepseek/work/nb_cell7.py").read_text(encoding="utf-8")
ns = {"__name__": "pinned"}
exec(compile(src, "<cell7>", "exec"), ns)
mods = ns["MODULES"]
print("modules", list(mods))
for k, v in mods.items():
    Path(r"analysis/deepseek/work/nb_" + k).write_text(v, encoding="utf-8")
    print(f"  {k:24s} {len(v):7d} chars  {v.count(chr(10)):5d} lines")
print("frozen b64 chars", len(ns.get("FROZEN_B64", "")))
