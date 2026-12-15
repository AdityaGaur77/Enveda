import sys
sys.stdout.reconfigure(encoding='utf-8')
for f in ['TASK_IDEAS2_glm.md','TASK_IDEAS2_kimi.md','TASK_IDEAS2_dsf.md']:
    print('=====', f)
    print(open('analysis/deepseek/'+f, encoding='utf-8').read()[:2500])
