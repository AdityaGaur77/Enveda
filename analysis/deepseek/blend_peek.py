import sys, io

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
tail = len(sys.argv) > 3 and sys.argv[3] == 'tail'
raw = open(path, 'rb').read()
for enc in ('utf-8', 'utf-16', 'utf-16-le', 'latin-1'):
    try:
        txt = raw.decode(enc)
        break
    except Exception:
        continue
lines = txt.splitlines()
print(f'# {path}: {len(lines)} lines, {len(raw)} bytes, enc={enc}')
sel = lines[-n:] if tail else lines[:n]
for ln in sel:
    print(ln)
