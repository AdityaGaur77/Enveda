import os
base=r'C:\Users\adity\Downloads\Enveda'
# find pc_ik14
for root,dirs,files in os.walk(os.path.join(base,'ext')):
    for fn in files:
        if fn=='pc_ik14.npy':
            print(os.path.join(root,fn))
# also check an_time_e2e input
inp=os.path.join(base,'analysis/deepseek/work/an_time_e2e/input')
print('inp', os.listdir(inp))
