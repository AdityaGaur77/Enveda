import sys, os, difflib, hashlib
sys.stdout.reconfigure(encoding='utf-8')
base = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5diff_cells'
for i in range(5):
    a=os.path.join(base,f'p524_cell32_payload{i}.txt'); b=os.path.join(base,f'p531s_cell32_payload{i}.txt')
    if not (os.path.exists(a) and os.path.exists(b)): print(i,'missing'); continue
    ta=open(a,encoding='utf-8').read(); tb=open(b,encoding='utf-8').read()
    print(i, len(ta), len(tb), 'SAME' if ta==tb else 'DIFF')
    if ta!=tb:
        d=list(difflib.unified_diff(ta.splitlines(), tb.splitlines(), lineterm='', n=3))
        print('  diff lines', len(d))
        open(os.path.join(base,f'd_c32_payload{i}.txt'),'w',encoding='utf-8').write('\n'.join(d))
