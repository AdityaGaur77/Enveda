import sys, os, difflib
sys.stdout.reconfigure(encoding='utf-8')
base = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5diff_cells'
a = open(os.path.join(base,'p524_cell32_payload4.txt'),encoding='utf-8').read()
b = open(os.path.join(base,'p531s_cell32_payload4.txt'),encoding='utf-8').read()
print(len(a), len(b))
d=list(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm='', n=3))
print(len(d))
open(os.path.join(base,'d_analogcore.txt'),'w',encoding='utf-8').write('\n'.join(d))
