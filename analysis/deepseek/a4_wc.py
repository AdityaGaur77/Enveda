import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\ideas4_A_nglm.md", encoding="utf-8").read()
print("words:", len(s.split()))
print("first line:", s.splitlines()[0])
