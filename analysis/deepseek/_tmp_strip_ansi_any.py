import re
import sys

src = sys.argv[1]
dst = sys.argv[2]
with open(src, encoding='utf-8', errors='replace') as f:
    data = f.read()
data = re.sub(r'\x1b\[[0-9;]*[a-zA-Z]', '', data)
with open(dst, 'w', encoding='utf-8') as f:
    f.write(data)
