import pathlib
t = pathlib.Path('analysis/deepseek/ideas4_d_tinsel.md').read_text(encoding='utf-8')
print(len(t.split()), 'words')
print(repr(t.splitlines()[0]))
