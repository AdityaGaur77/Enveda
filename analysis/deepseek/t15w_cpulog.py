p = r'C:\Users\adity\Downloads\Enveda\work\out_r2b\casmi26-p531r2b-cpu.log'
txt = open(p, encoding='utf8', errors='replace').read()
open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\t15w_cpu_tail.txt', 'w', encoding='utf8').write(txt)
import re
for ln in txt.split('\n'):
    if re.search(r'\[e160|elapsed|seconds|chunk|budget|Cell |cell |status', ln, re.I):
        print(ln[:300])
