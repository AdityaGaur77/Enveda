import json, os
d = r'C:\Users\adity\AppData\Local\Temp\opencode\cpu_out\fi-cpu'
p = os.path.join(d, 'p5tail_runner.log')
if os.path.exists(p):
    s = open(p, encoding='utf8', errors='replace').read()
    print('p5tail_runner.log tail:')
    print('\n'.join(s.strip().splitlines()[-25:])[:2500])
log = os.path.join(d, 'casmi26-vt509-nist-fi-cpu.log')
txt = open(log, encoding='utf8', errors='replace').read()
import re
for key in ('[fi]', 'fi_audit', 'Traceback', 'Error', 'Killed', 'MemoryError', 'exit code 1'):
    idx = [m.start() for m in re.finditer(re.escape(key), txt)]
    print(f'--- {key}: {len(idx)} hits')
    for i in idx[-2:]:
        print('   ', txt[max(0, i - 300):i + 500].replace('\\n', ' | ')[:800])
