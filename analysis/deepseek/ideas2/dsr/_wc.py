import sys, re
sys.stdout.reconfigure(encoding='utf-8')
t = open('analysis/deepseek/ideas2_dsr.md', encoding='utf-8').read()
# strip markdown table pipes / headings for a plain-prose count
words = re.findall(r"[A-Za-z0-9±−–—./%+@_*()\[\]<>→…:=#'-]+", t)
print('total tokens', len(words))
print('first line:', t.splitlines()[0])
# crude whitespace count
print('whitespace words', len(t.split()))
