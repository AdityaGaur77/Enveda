import sys, os, time
from pathlib import Path

root = Path(sys.argv[1])
pat = sys.argv[2].lower() if len(sys.argv) > 2 else ''
rows = []
for dirpath, dirnames, filenames in os.walk(root):
    for f in filenames:
        if pat and pat not in f.lower() and pat not in dirpath.lower():
            continue
        p = Path(dirpath) / f
        try:
            st = p.stat()
        except Exception:
            continue
        rows.append((st.st_mtime, st.st_size, str(p)))
rows.sort(reverse=True)
for m, s, p in rows[:80]:
    print(f'{time.strftime("%Y-%m-%d %H:%M", time.localtime(m))}  {s:>10}  {p}')
print(len(rows), 'files')
