p = r'analysis\deepseek\r14_pick.py'
s = open(p, encoding='utf-8').read()
a = s.count('prior: str = "history"')
b = s.count('default="history"')
s = s.replace('prior: str = "history"', 'prior: str = "coin"')
s = s.replace('default="history"', 'default="coin"')
open(p, 'w', encoding='utf-8').write(s)
print('replaced', a, b)
