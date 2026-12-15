import json, io, sys, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
src = ''.join(cells[14]['source'])
# find the _post assignment start
i = src.find('_post = ')
code = src[i + len('_post = '):]
# the string is a single quoted python literal with escapes; eval it safely
s = eval(code.split('\n_assert')[0] if '_assert' in code else code.split('\nassert')[0])
open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\_r2_parallax_physical.txt', 'w', encoding='utf-8').write(s)
print('written', len(s))
# print the promotion/merge section
lines = s.split('\n')
for j, line in enumerate(lines):
    if re.search(r'def apply|slot 0|insert|pop\(|move|top1|allow_top|new_order|order\[0\]|del |rank 2|positions', line, re.I):
        print(f'{j+1:4d}: {line[:170]}')
