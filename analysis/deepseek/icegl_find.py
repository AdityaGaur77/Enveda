import io
import re
import sys

p = sys.argv[1]
pat = re.compile(sys.argv[2])
s = io.open(p, encoding='utf-8', errors='replace').read()
n = 0
for m in pat.finditer(s):
    a, b = max(0, m.start() - 120), min(len(s), m.end() + 120)
    print('---', m.start())
    print(s[a:b].replace('\\n', '\n'))
    n += 1
    if n >= int(sys.argv[3] if len(sys.argv) > 3 else 12):
        break
print('hits', n)
