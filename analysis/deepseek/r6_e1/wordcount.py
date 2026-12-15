import io
import re
t = io.open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r6_e1.md', encoding='utf-8').read()
print('words:', len(re.findall(r'\S+', t)))
lines = t.splitlines()
print('n lines:', len(lines))
print('line 1:', lines[0][:80])
print('PENDING in first 5 lines:', any('PENDING' in l for l in lines[:5]))
