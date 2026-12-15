import re
t = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r6_agg.md", encoding="utf-8").read()
words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-\.,%/\[\]():;+−·]+", t)
print("wordsish", len(words))
print("plain split", len(t.split()))
