import difflib
from pathlib import Path
W = Path(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work')
a = (W / 't13_cell41.txt').read_text(encoding='utf8').splitlines()
b = (W / 't13_pos_cell41.txt').read_text(encoding='utf8').splitlines()
for line in difflib.unified_diff(a, b, 'wcap', 'pos', lineterm='', n=2):
    print(line)
