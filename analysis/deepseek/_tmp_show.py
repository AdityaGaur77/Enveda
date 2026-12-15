p=r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/r9_tims_pipe.py'
lines=open(p).readlines()
for i in range(250,290):
    print(f'{i+1}:{lines[i]}', end='')
