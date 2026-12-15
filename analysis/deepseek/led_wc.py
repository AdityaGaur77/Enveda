import io
t = io.open('analysis/deepseek/ideas4_d_dsr.md', encoding='utf-8').read()
print('words', len(t.split()), 'lines', len(t.splitlines()), 'line1', repr(t.splitlines()[0]))
