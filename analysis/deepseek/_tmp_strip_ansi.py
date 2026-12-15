import re

with open('analysis/deepseek/logs/R5I_W_seaglass.log', encoding='utf-8', errors='replace') as f:
    data = f.read()
data = re.sub(r'\x1b\[[0-9;]*[a-zA-Z]', '', data)
with open('analysis/deepseek/_tmp_r5i_w_stripped.log', 'w', encoding='utf-8') as f:
    f.write(data)
