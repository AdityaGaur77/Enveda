import pathlib
t = pathlib.Path(r"analysis/deepseek/an_veto.md").read_text(encoding="utf-8")
print("words", len(t.split()), "lines", t.count("\n") + 1)
for x in ["0.052", "640 cells", "~200", "95-98", "98%", "0.36 ", "TODO", "XXX"]:
    if x in t:
        print("FLAG", repr(x))
