import io
import re
import sys

for p in sys.argv[1:]:
    s = io.open(p, encoding='utf-8', errors='replace').read()
    counts = {k: len(re.findall(re.escape(k), s, re.I)) for k in
              ['iceberg', 'glacier', 'gen.pt', 'inten.pt', 'glacier.pt', 'FROZEN_B64',
               'massspecgym', 'nist', 'nplib', 'canopus', 'gnps', 'ms-pred']}
    print(p, len(s), counts)
