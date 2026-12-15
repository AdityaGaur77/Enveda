import pathlib

p = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\absent_all.py")
lines = p.read_text(encoding="utf-8").splitlines()
out, drop = [], False
for ln in lines:
    if ln.startswith("# rank histogram + window-size histogram (the TASK_ABSENT"):
        drop = True
        continue
    if drop:
        if ln.strip() == "for c in (\"rank_pop\", \"rank_model\", \"rank_blend\")}":
            drop = False
        continue
    out.append(ln)
p.write_text("\n".join(out) + "\n", encoding="utf-8")
print("lines now", len(out))
