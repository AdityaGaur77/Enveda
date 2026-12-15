import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
for f in ['mist1','generators','big_class3','big_depth','an_self','an_origin']:
    p=f'analysis/deepseek/{f}.md'
    try:
        t=open(p,encoding='utf-8').read()
    except FileNotFoundError:
        print('MISSING',f); continue
    print('='*20,f, len(t.split()))
    print(t[:2500]); print()
