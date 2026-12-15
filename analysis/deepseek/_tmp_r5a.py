import os
p=r'C:\Users\adity\Downloads\Enveda\analysis\deepseek'
for fn in sorted(os.listdir(p)):
    if fn.startswith('r5_analy') or fn.startswith('r5_analysis'):
        print(fn)
# also look at work
w=os.path.join(p,'work')
for fn in sorted(os.listdir(w)):
    if 'r5_analysis' in fn:
        print('W',fn)
