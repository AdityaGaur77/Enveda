import io
import re
import sys

pat = re.compile(sys.argv[1], re.I)
for p in sys.argv[2:]:
    s = io.open(p, encoding='utf-8', errors='replace').read()
    print('=' * 90)
    print(p)
    for m in pat.finditer(s):
        a, b = max(0, m.start() - 260), min(len(s), m.end() + 260)
        seg = s[a:b].replace('\n', '\\n')
        print(f'  @{m.start()} {seg}')
