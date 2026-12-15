path = 'analysis/deepseek/r5_ideas_w_seaglass.md'
lines = open(path, encoding='utf-8').read().splitlines()
words = len(' '.join(lines).split())
print('LINE1:', repr(lines[0]))
print('WORDS:', words)
