import pathlib

p = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\absent_all.py")
lines = p.read_text(encoding="utf-8").splitlines()
marker = 'print("\\nrank histogram in the tier window:")'
endm = 'print("   the frozen merge inserts 5 tier candidates -> +0.0048 measured (big_depth)")'
idx = [i for i, l in enumerate(lines) if l.strip() == marker]
print("markers at", idx)
if len(idx) >= 2:
    start = idx[1]
    end = next(i for i, l in enumerate(lines) if l.strip() == endm)
    lines = lines[:start] + lines[end + 1:]
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("lines now", len(lines))
