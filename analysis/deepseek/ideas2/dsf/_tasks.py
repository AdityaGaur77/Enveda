import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
for f in ['TASK_AN_POPISO','TASK_CE','TASK_AN_RING2','TASK_AN_LIT','TASK_AN_DIAG','TASK_IDEAS2','TASK_AN_KEY','TASK_AN_KEY2','TASK_SERIES','TASK_ADDUCT','TASK_ADDUCT1']:
    p=f'analysis/deepseek/{f}.md'
    try:
        t=open(p,encoding='utf-8').read()
    except FileNotFoundError:
        print('MISSING',f); continue
    print('='*20,f)
    print(t[:1800])
    print()
