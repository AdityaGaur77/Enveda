import sys
p = 'analysis/deepseek/an_cols.md'
t = open(p, encoding='utf-8').read()
print('words', len(t.split()), 'lines', len(t.splitlines()))
print(t.splitlines()[0])
