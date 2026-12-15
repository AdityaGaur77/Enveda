import re, sys
p = 'analysis/formulainj/_frozen/cells/f36.py'
s = open(p, encoding='utf8').read()
for m in re.finditer('v1engine', s):
    i = m.start()
    print('---', i)
    print(s[max(0, i - 400):i + 200])
