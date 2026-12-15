import io
import sys

t = io.open(sys.argv[1], encoding='utf-8').read()
print(len(t.split()))
