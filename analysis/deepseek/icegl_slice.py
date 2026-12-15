import io
import sys

p = sys.argv[1]
start = int(sys.argv[2])
end = int(sys.argv[3])
s = io.open(p, encoding='utf-8', errors='replace').read()
print(s[start:end].replace('\\n', '\n'))
